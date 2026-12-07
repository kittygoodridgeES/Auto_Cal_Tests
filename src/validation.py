"""
Validation cut: cuts a band of grooves at each target width, then photographs the
stationary disc several times and checks the measured widths against the targets.

run_validation() returns True (pass), False (fail) or None (stopped before finishing).
"""

import logging
import random
import threading
import time
from pathlib import Path
import matplotlib.pyplot as plt
import cv2
import numpy as np
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from camera.camera_grab import Stream
from camera.gw_analysis_stationary import analyse_frame
from src.cutter_functions import move_piezo

from constants import cutter_positioning as cutter
from constants import timeouts as timeout
from constants import general as gen
from constants import camera_constants as cam_const

from src.api_requests import APIRequests
from src.mqtt_retrieval import MQTTClient


# PackML numbers used by the cutter - check these match your PLC
PACKML_STATES_BY_NAME = {name: code for code, name in cutter.PACKML_STATES.items()}
PACKML_MODES_BY_NAME = {name: code for code, name in cutter.PACKML_MODES.items()}

STATE_STOPPED = PACKML_STATES_BY_NAME["PML_StateStopped"]
STATE_IDLE = PACKML_STATES_BY_NAME["PML_StateIdle"]
STATE_EXECUTE  = PACKML_STATES_BY_NAME["PML_StateExecute"]


MODE_MAINTENANCE = PACKML_MODES_BY_NAME["ModeMaintenance"]
MODE_SETUP = PACKML_MODES_BY_NAME["ModeSetUp"]


# Grooves cut per band. The band timer starts when each piezo move is requested,
# so every band (piezo move + flat plateau) spans exactly this many grooves on
# the disc - only the split between transition and plateau depends on how long
# the move took.
GROOVES_PER_BAND = int(round(cutter.VALIDATION_S / cutter.REV_S))        # 10
SAMPLES_PER_BAND = round(GROOVES_PER_BAND / 2)        # 5 measured grooves per band
BAND_SLACK = 2        # readings either side of GROOVES_PER_BAND a band may span (missed / extra grooves)

IGNORED_TARGETS = (45,)         # Targets (um) that are measured and plotted but don't count towards pass/fail

CAMERA_START_TIMEOUT_S = 15      # wait this long for the first frame of each attempt
CAMERA_CONNECT_ATTEMPTS = 3      # attempts per connect (start-up, or one reconnect)
CAMERA_RETRY_DELAY_S = 5         # pause between attempts, gives the camera/driver time to release
PHOTO_FRAME_TIMEOUT_S = 5       # wait this long for a frame when taking each photo
PHOTO_MAX_RECONNECTS = 3        # camera reconnects allowed per photo before the validation fails

if cutter.PIEZO_GROOVES + SAMPLES_PER_BAND > GROOVES_PER_BAND:
    raise ValueError("Not enough grooves in each band - increase cutter.VALIDATION_S or reduce cutter.PIEZO_GROOVES")


class LatestFrame:
    """Holds only the newest camera frame; written by the camera thread."""

    def __init__(self):
        self._lock = threading.Lock()
        self._new = threading.Event()
        self._img = None
        self.received = 0

    def put(self, img):                  # used as Stream.run(frame_callback=...)
        # convert now: gives our own copy, so the camera can safely reuse its buffer
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        with self._lock:
            self._img = gray
            self.received += 1
        self._new.set()

    def get(self, timeout):
        """Newest frame not yet returned, or None if none arrives within timeout."""
        if not self._new.wait(timeout):
            return None
        with self._lock:
            self._new.clear()
            return self._img


class CameraRunner:
    """
    Runs the manufacturer's blocking Stream.run() in a background thread and
    can restart it.

    Each attempt gets its OWN stop event. Previously the camera thread set the
    program's shared stop event when it died, which shut everything down;
    now a camera failure only ends that attempt, and the caller decides
    whether to reconnect.
    """

    def __init__(self, logger, cutter_no, latest,
                 start_timeout=CAMERA_START_TIMEOUT_S,
                 max_attempts=CAMERA_CONNECT_ATTEMPTS,
                 retry_delay_s=CAMERA_RETRY_DELAY_S,
                 join_timeout=5.0, on_frame=None):
        self.logger = logger
        self.on_frame = on_frame          # optional extra callback per frame, e.g. GUI preview
        self.cutter_no = cutter_no
        self.latest = latest
        self.start_timeout = start_timeout
        self.max_attempts = max_attempts
        self.retry_delay_s = retry_delay_s
        self.join_timeout = join_timeout
        self._thread = None
        self._stop = None
        self._errors = []
        self.last_error = None
        self.reconnects = 0

    def _frame(self, img):
        self.latest.put(img)
        if self.on_frame is not None:
            self.on_frame(img)

    def _run(self, stream, stop, errors):
        try:
            stream.run(stop, frame_callback=self._frame)
        except BaseException as e:
            errors.append(e)
        finally:
            stop.set()            # ends this attempt only - not the program

    def alive(self):
        """True while the current attempt's thread is running and hasn't failed."""
        return (self._thread is not None and self._thread.is_alive()
                and not self._stop.is_set() and not self._errors)

    @property
    def error(self):
        return self._errors[0] if self._errors else None

    def stop(self):
        """Stop the current attempt. False if the thread won't exit (camera may still be held)."""
        if self._thread is None:
            return True
        self._stop.set()
        self._thread.join(timeout=self.join_timeout)
        if self._thread.is_alive():
            self.logger.error("Camera thread still running after %.0f s - camera may not be released",
                              self.join_timeout)
            return False
        self._thread = None
        return True

    def _attempt(self):
        # a fresh Stream each time, in case a failed one can't be reused
        stream = Stream(self.logger, self.cutter_no)
        stop = threading.Event()
        errors = []
        self.latest.get(timeout=0)    # drop any frame left over from a previous attempt
        t = threading.Thread(target=self._run, args=(stream, stop, errors), name="camera", daemon=True)
        self._thread, self._stop, self._errors = t, stop, errors
        t.start()
        got_frame = self.latest.get(timeout=self.start_timeout) is not None
        return got_frame and not errors and t.is_alive()

    def connect(self, abort=None, max_time_s=None):
        """
        Try up to max_attempts times. Returns True once frames are arriving.
        abort:      event that cancels retrying (e.g. the program's stop event)
        max_time_s: stop retrying once this much time has passed (an attempt
                    already in progress can overrun it by up to start_timeout)
        """
        t_end = None if max_time_s is None else time.monotonic() + max_time_s
        for attempt in range(1, self.max_attempts + 1):
            if abort is not None and abort.is_set():
                break
            if not self.stop():        # previous attempt must release the camera first
                break
            try:
                ok = self._attempt()
            except Exception as e:     # Stream() itself can fail, e.g. camera not found
                self._errors = [e]
                ok = False
            if ok:
                if attempt > 1:
                    self.logger.info("Camera connected on attempt %d/%d", attempt, self.max_attempts)
                return True

            self.last_error = self.error or "no frames"
            self.logger.warning("Camera connect attempt %d/%d failed: %r",
                                attempt, self.max_attempts, self.last_error)
            if attempt == self.max_attempts:
                break
            if t_end is not None and time.monotonic() + self.retry_delay_s >= t_end:
                self.logger.warning("Camera reconnect out of time (%.0f s limit)", max_time_s)
                break
            if abort is not None:
                if abort.wait(self.retry_delay_s):
                    break
            else:
                time.sleep(self.retry_delay_s)

        self.stop()
        return False


class ValidationSide:
    def __init__(self, logger, log_folder, stop_event, api, mqtt, mmum, y_int, frame_sink=None):
        self.logger = logger
        self.log_folder = log_folder
        self.stop_event = stop_event
        self.api = api
        self.mqtt = mqtt
        self.mmum = float(mmum)
        self.y_int = float(y_int)
        self.frame_sink = frame_sink      # called with frames for the GUI camera panel
        self._cutter_running = False      # True while the cutter needs stopping on exit
        self._last_shown = 0.0

    # --- helpers --- #
    def _state(self):
        return int(self.api.get("packml_state"))

    def _mode(self):
        return int(self.api.get("packml_mode"))

    def wait_for(self, condition, description, timeout_=timeout.STATE_TIMEOUT, poll=0.1):
        """Poll condition() until it returns True, or raise TimeoutError."""
        deadline = time.monotonic() + timeout_
        while not condition():
            if self.stop_event.is_set():
                raise RuntimeError(f"Stopped while waiting for: {description}")
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"Timed out after {timeout_}s waiting for: {description} "
                    f"(packml_state={self.api.get('packml_state')}, "
                    f"packml_mode={self.api.get('packml_mode')})")
            time.sleep(poll)

    def _sleep_until(self, deadline):
        """Wait until deadline. Returns False if stopped first."""
        while time.monotonic() < deadline:
            if self.stop_event.is_set():
                return False
            time.sleep(0.05)
        return True

    def _publish(self, img):
        """Send a scaled-down copy of a camera frame to the GUI, about 10 times a second."""
        if self.frame_sink is None:
            return
        now = time.monotonic()
        if now - self._last_shown < 0.1:
            return
        self._last_shown = now
        s = min(1.0, 1280 / img.shape[1])
        self.frame_sink(cv2.resize(img, None, fx=s, fy=s) if s < 1 else img.copy())

    # --- main entry point --- #
    def run_validation(self, cutter_no):
        """Returns True (pass), False (fail) or None (stopped before finishing)."""
        stop = self.stop_event
        latest = LatestFrame()
        camera = CameraRunner(self.logger, cutter_no, latest, on_frame=self._publish)
        self._cutter_running = False
        pass_fail = False

        centre = cam_const.CENTRE[0] if cutter_no[0:1] == "1" else cam_const.CENTRE[1]

        self.logger.info("Starting validation")
        config = self.api.get("config")
        original_head_drop_pos = float(config["PROCESS_POSITIONS_HEADDROPPOSITION"])
        self.logger.info(f"For gws: {cutter.VALIDATION_WIDTHS}")
        piezo_positions = [((self.mmum * w) + self.y_int) for w in cutter.VALIDATION_WIDTHS]
        self.logger.info(f"Piezo positions: {piezo_positions}")
        for w, p in zip(cutter.VALIDATION_WIDTHS, piezo_positions):
            self.logger.info(f"Target {w} um -> piezo {p:.3f}")

        # start the camera - retried, and done before changing anything on the cutter.
        # The camera has its own stop event, so if it drops out during the cut the
        # cut carries on; it is reconnected before the photos are taken.
        if not camera.connect(abort=stop):
            raise RuntimeError(f"Camera did not start after {camera.max_attempts} attempts "
                               f"({camera.last_error!r}) - cutter left unchanged")
        self.logger.info("Camera running")

        saved_samples = []
        finished = False
        try:
            # make the validation cut and sample with photos
            self._cut_and_sample(piezo_positions, camera, latest, saved_samples)

            # iterate through the photo list and perform stationary analysis
            self.logger.info("Analysing the validation photos")
            width_array = []
            for i in range(1, gen.SAMPLE_NO + 1):
                image_pathway = f"{self.log_folder}/val_sample_{i}.png"
                frame = cv2.imread(image_pathway)
                widths, land = analyse_frame(frame, centre)
                width_array.append(np.asarray(widths).tolist())
            self.logger.info(width_array)
            self.logger.info("Validation analysis complete")

            pass_fail = self.analyse_widths(width_array)
            finished = True

        finally:
            self.logger.info("Validation has ended")
            if self._cutter_running:
                try:
                    self.api.command("stop")
                    self.wait_for(lambda: self._state() == STATE_STOPPED, "cutter to stop after the cut")
                    self.logger.info("Cutter stopped during clean-up")
                except Exception:
                    self.logger.exception("Could not stop the cutter during clean-up")
            stop.set()                                    # as before: marks the run as ended
            camera.stop()                                 # logs an error if the camera isn't released
            try:
                self.api.set("head_drop_pos", original_head_drop_pos)
                self.logger.info(f"Head drop position restored to {original_head_drop_pos}")
            except Exception:
                self.logger.exception("Could not restore head drop position")

        if not finished:
            self.logger.info("Validation stopped before it finished")
            return None
        return pass_fail

    # --- analysis of the measured widths --- #
    def analyse_widths(self, width_array):
        """
        Judge the measured widths (one list per photo) against the validation targets.

        Saves two plots in the log folder:
          complete_validation_gw.png  - every sample, any removed sample marked
          groove_width_validation.png - only the samples used for pass/fail

        Returns True (pass: half or more of the samples used pass) or False (fail). Needs no hardware, so it can be re-run
        on logged widths.
        """
        # readings run from the last band cut to the first, so the targets are
        # reversed; the first band cut (VALIDATION_WIDTHS[0], the drop-in band)
        # is the final block and is ignored
        val_targets = cutter.VALIDATION_WIDTHS[1:][::-1]
        self.logger.info(f"Validation targets: {val_targets}")
        n_bands = len(cutter.VALIDATION_WIDTHS)
        all_names = [str(i + 1) for i in range(len(width_array))]

        # judge every sample first so the complete plot shows them all
        _, all_results, tolerance = self.check_all_sides(width_array, val_targets)

        self.logger.info(f"Tolerance margin based on mmum: ±{tolerance}um")

        # remove a sample that doesn't follow the others before pass/fail
        bumpy = self.are_any_bumpy(width_array, n_bands=n_bands)
        removed = {}
        if bumpy is not None:
            self.logger.info(f"Removing sample {all_names[bumpy]} before pass/fail")
            removed[bumpy] = "removed - bumpy"
        kept = [i for i in range(len(width_array)) if i not in removed]

        clean_widths = [width_array[i] for i in kept]
        clean_results = {new: all_results[old] for new, old in enumerate(kept)}
        clean_names = [all_names[i] for i in kept]
        # overall pass when half or more of the samples used pass
        n_passed = sum(1 for p, _ in clean_results.values() if p)
        n_used = len(clean_results)
        pass_fail = n_used > 0 and 2 * n_passed >= n_used
        self.logger.info(f"{n_passed} of {n_used} samples passed "
                         f"(need at least half) -> {'PASS' if pass_fail else 'FAIL'}")

        for i in kept:
            for b in all_results[i][1]:
                verdict = "pass" if b["passed"] else "FAIL"
                if b["ignored"]:
                    verdict += " (ignored for pass/fail)"
                self.logger.info(f"Sample {all_names[i]} target {b['target']:g}: "
                                 f"mean {b['mean']:.1f} ({b['mean_deviation']:+.1f}) over readings "
                                 f"{b['start']}-{b['end'] - 1} -> {verdict}")


        
        #self.logger.info(f"Validation result: {pass_fail}")

        result_text = "PASS" if pass_fail else "FAIL"
        fig_all = self.plot_results(width_array, all_results, tolerance, side_names=all_names,
                                    removed=removed,
                                    title=f"All samples (overall {result_text})",
                                    save_path=f"{self.log_folder}/complete_validation_gw.png")
        fig_clean = self.plot_results(clean_widths, clean_results, tolerance, side_names=clean_names,
                                      title=f"Samples used for pass/fail - {result_text}",
                                      save_path=f"{self.log_folder}/groove_width_validation.png")
        plt.close(fig_all)
        plt.close(fig_clean)
        return pass_fail

    # --- cutting and photographing --- #
    def _cut_and_sample(self, piezo_positions, camera, latest, saved_samples):
        # """Cut each validation band, then photograph the stopped disc.
        # Returns True when done, False if stopped. Raises on errors."""
        api, mqtt, stop = self.api, self.mqtt, self.stop_event

        api.set("head_drop_pos", cutter.VAL_DROP_IN)
        self.logger.info(f"Drop in pitch set to {cutter.DROPIN_PITCH}") 
        # cutter stopped -> setup mode -> reset to IDLE
        if self._state() != STATE_STOPPED:
            api.command("stop")
            self.wait_for(lambda: self._state() == STATE_STOPPED, "cutter to stop")
        if self._mode() != MODE_SETUP:
            api.command("mode_setup")
            self.wait_for(lambda: self._mode() == MODE_SETUP, "setup mode")
        else:
            self.logger.info("Cutter already in setup mode")
        api.command("reset")
        self.wait_for(lambda: self._state() == STATE_IDLE, "reset to finish (IDLE)")
        self.logger.info("Cutter reset")

        #check that there is a disc present
        if not self.mqtt.monitor("record_present"):
            raise RuntimeError("No disc present - cannot start calibration")
        
        #attempt to move to initial piezo position
        move_piezo(api, mqtt, piezo_positions[0])
        self.logger.info(f"Piezo goal: {piezo_positions[0]} moved to {mqtt.monitor('piezo_actual')}")

        # start the cut
        api.command("start")
        self._cutter_running = True
        api.set("setup_cut", True)
        self.logger.info("Setup cut started")

        while float(mqtt.monitor("head_pos")) > cutter.DROPIN_PITCH:
            if stop.is_set():
                return
            time.sleep(0.1)
        self.logger.info("Head has reached cutting position")


        time.sleep(cutter.REV_S)                      # let the drop sequence finish
        actual = float(mqtt.monitor("piezo_actual"))
        if abs(actual - piezo_positions[0]) > 0.01:   # tolerance in piezo units - adjust
            self.logger.info(f"Piezo drifted to {actual:.4f} during head drop - moving back")
            move_piezo(api, mqtt, piezo_positions[0])
        else:
            self.logger.info(f"Piezo still at {actual:.4f} - no move needed")

        # cut each band for VALIDATION_S.
        # The band timer starts when the move is requested (not when it finishes),
        # so every band spans exactly GROOVES_PER_BAND grooves on the disc - the
        # band segmentation relies on this.
        next_move = time.monotonic() + cutter.VALIDATION_S
        self.logger.info(f"Cutting at {cutter.VALIDATION_WIDTHS[0]} um")
        for width, pos in zip(cutter.VALIDATION_WIDTHS[1:], piezo_positions[1:]):
            if not self._sleep_until(next_move):
                return
            move_start = time.monotonic()
            next_move = move_start + cutter.VALIDATION_S    # band timer starts as the move is asked for
            move_piezo(api, mqtt, pos)
            move_s = time.monotonic() - move_start
            self.logger.info(f"Cutting at {width} um (piezo move took {move_s:.1f} s, "
                             f"~{move_s / cutter.REV_S:.1f} grooves of transition)")
            if time.monotonic() > next_move:
                self.logger.warning(f"Piezo move to {width} um took longer than {cutter.VALIDATION_S} s")
        if not self._sleep_until(next_move):               # last band gets its full window
            return

        # stop the cut
        api.command("stop")
        self.wait_for(lambda: self._state() == STATE_STOPPED, "cutter to stop after the cut")
        self._cutter_running = False
        self.logger.info("Validation cut complete")

        api.command("reset")
        self.wait_for(lambda: self._state() == STATE_IDLE, "reset to finish (IDLE)")

        #sample 4 places on the disc
        #put cutter into maintenance mode
        if self._mode() != MODE_MAINTENANCE:
            api.command("mode_maintenance")
            self.wait_for(lambda: self._mode() == MODE_MAINTENANCE, "maintenance mode")
                
        # start cutter for a random time period between 0 and 1.8 seconds
        photos = []
        for i in range(0, gen.SAMPLE_NO, 1):
            # turn platter for a random amount of time
            api.command("reset")
            self.wait_for(lambda: self._state() == STATE_IDLE, "reset to IDLE before sample")
            self.logger.info("Taking photo %d of %d", i + 1, gen.SAMPLE_NO)
            api.command("start")
            self._cutter_running = True
            r = random.uniform(0, 1.8)
            time.sleep(cutter.REV_S + r)
            api.command("stop")
            self.wait_for(lambda: self._state() == STATE_STOPPED, "cutter to stop after the cut")
            self._cutter_running = False

            #save frame - reconnects the camera first if it has dropped out
            frame = self._take_photo(camera, latest, i + 1)
            path = Path(self.log_folder) / f"val_sample_{i+1}.png"
            photos.append(frame)
            cv2.imwrite(str(path), frame)
        self.logger.info("Validation photos taken")
        return

    def _take_photo(self, camera, latest, photo_no):
        """
        A fresh frame of the stopped disc. If the camera has dropped out (during
        the cut or since the last photo), or no frame arrives, reconnect and try
        again - up to PHOTO_MAX_RECONNECTS times - before giving up.
        """
        for attempt in range(PHOTO_MAX_RECONNECTS + 1):
            if camera.alive():
                latest.get(timeout=0)         # drop any frame taken before / while the disc stopped
                frame = latest.get(timeout=PHOTO_FRAME_TIMEOUT_S)
                if frame is not None:
                    return frame
                self.logger.warning("No frame for photo %d within %d s", photo_no, PHOTO_FRAME_TIMEOUT_S)
                reason = f"no frame within {PHOTO_FRAME_TIMEOUT_S} s"
            else:
                reason = repr(camera.error) if camera.error else "camera thread ended"

            if attempt == PHOTO_MAX_RECONNECTS:
                break
            self.logger.warning("Camera lost before photo %d (%s) - reconnecting (%d/%d)",
                                photo_no, reason, attempt + 1, PHOTO_MAX_RECONNECTS)
            if not camera.connect(abort=self.stop_event):
                if self.stop_event.is_set():
                    raise RuntimeError("Stopped while reconnecting the camera")
                raise RuntimeError(f"Camera reconnect failed before photo {photo_no} "
                                   f"({camera.last_error!r})")
            self.logger.info("Camera reconnected - taking photo %d", photo_no)

        raise RuntimeError(f"No camera frame for photo {photo_no} after "
                           f"{PHOTO_MAX_RECONNECTS} reconnects")

    # --- band finding --- #
    def are_any_bumpy(self, width_array, n_bands, tol=5.0, odd_fraction=0.5, agree_fraction=0.75,
                      **segment_kwargs):
        """
        Overlay all the samples where every one of them is in a plateau and find
        a sample that doesn't follow the same pattern as the others.

        1. Split each sample into `n_bands` bands with segment_bands and keep only
           the reading indices that are inside a band on *every* sample. Each
           continuous run of these indices is one overlaid plateau.
        2. On each overlaid plateau, take each sample's median and compare it to
           the median of the other samples -> that sample's offset there.
        3. A sample is bumpy if
             - its offset is bigger than `tol` on at least `odd_fraction` of the
               overlaid plateaus, and
             - the other samples agree with each other (all within `tol` of their
               own median) on at least `agree_fraction` of the overlaid plateaus.
           The second condition stops a 2-vs-2 split, or samples that are all
           scattered, from blaming one sample.

        Assumes reading index i is the same groove in every sample.

        Returns the index of the bumpy sample in width_array, or None.
        """
        arrays = [np.asarray(s, dtype=float) for s in width_array]
        n = len(arrays)
        if n < 3:
            self.logger.info("Fewer than 3 samples - cannot tell which one is bumpy.")
            return None
        length = min(len(a) for a in arrays)

        # 1. overlay: readings that are in a plateau on every sample
        in_all = np.ones(length, dtype=bool)
        for a in arrays:
            mask = np.zeros(length, dtype=bool)
            for s, e in self.segment_bands(a, n_bands, **segment_kwargs):
                mask[s:min(e, length)] = True
            in_all &= mask
        idx = np.flatnonzero(in_all)
        if idx.size == 0:
            self.logger.warning("No readings where all samples are in a plateau - bumpy check skipped.")
            return None
        runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
        segments = [(int(r[0]), int(r[-1]) + 1) for r in runs]

        # 2. level of each sample on each overlaid plateau
        levels = np.array([[np.median(a[s:e]) for s, e in segments] for a in arrays])

        # 3. each sample vs the others
        candidates = []
        for i in range(n):
            others = np.delete(levels, i, axis=0)
            ref = np.median(others, axis=0)
            offsets = levels[i] - ref
            off_frac = np.mean(np.abs(offsets) > tol)
            agree_frac = np.mean(np.all(np.abs(others - ref) <= tol, axis=0))
            self.logger.info(f"Sample {i + 1} offset from others per plateau: "
                             f"{np.round(offsets, 2).tolist()}")
            if off_frac >= odd_fraction and agree_frac >= agree_fraction:
                candidates.append(i)

        if len(candidates) == 1:
            self.logger.warning(f"Sample {candidates[0] + 1} is bumpy - it doesn't follow the other samples.")
            return candidates[0]
        if len(candidates) > 1:
            self.logger.warning("More than one sample looks bumpy ("
                                + ", ".join(str(i + 1) for i in candidates)
                                + ") - none removed.")
        else:
            self.logger.info("No bumpy sample found.")
        return None

    def segment_bands(self, values, n_bands, pitch=GROOVES_PER_BAND, slack=BAND_SLACK,
                      min_size=3, edge_tol=3.0, min_keep=3):
        """
        Split `values` into exactly `n_bands` consecutive bands - every band is
        assumed to be present, however noisy it is.

        Band lengths are constrained by the known groove count per band:
          - inner bands span pitch +/- slack readings (pitch = VALIDATION_S / REV_S)
          - the first band (last cut, ends at the stop) spans min_size..pitch+slack
          - the final band (drop-in band, ignored) takes whatever readings remain
        Within those limits the split points are chosen to make each band as flat
        as possible (least absolute deviation from each band's median), so a big
        ramp between two bands can no longer steal a band from a small step.

        Then transition readings are trimmed off each end of a band: a reading is
        trimmed only if it is more than `edge_tol` from the band's median AND lies
        towards the neighbouring band (i.e. it is on the ramp between the two).
        Readings that sit on the far side (overshoot / settling) are kept, so they
        count towards the band mean. At least `min_keep` readings are always kept.

        pitch=None removes the length constraint on inner bands.

        Returns a list of n_bands (start, end) index pairs, end exclusive.
        """
        v = np.asarray(values, dtype=float)
        n = len(v)
        if n_bands < 1:
            raise ValueError("n_bands must be at least 1")
        if pitch:
            lo, hi = max(min_size, pitch - slack), pitch + slack
        else:
            lo, hi = min_size, n

        def length_ok(k, length):
            if length < min_size:
                return False
            if k == n_bands:          # final band: whatever is left
                return True
            if k == 1:                # last band cut: may be cut short by the stop / image edge
                return length <= hi
            return lo <= length <= hi

        def cost(i, j):
            b = v[i:j]
            return float(np.sum(np.abs(b - np.median(b))))

        # best[k][j]: lowest cost of splitting v[:j] into k bands
        inf = float("inf")
        best = np.full((n_bands + 1, n + 1), inf)
        prev = np.zeros((n_bands + 1, n + 1), dtype=int)
        best[0][0] = 0.0
        for k in range(1, n_bands + 1):
            ends = [n] if k == n_bands else range(1, n + 1)
            for j in ends:
                for i in range(j):
                    if best[k - 1][i] == inf or not length_ok(k, j - i):
                        continue
                    c = best[k - 1][i] + cost(i, j)
                    if c < best[k][j]:
                        best[k][j], prev[k][j] = c, i
        if best[n_bands][n] == inf:
            raise ValueError(f"{n} readings can't be split into {n_bands} bands of "
                             f"{lo}-{hi} readings - check the photo / groove detection")

        cuts, j = [], n
        for k in range(n_bands, 0, -1):
            i = prev[k][j]
            cuts.append((int(i), int(j)))
            j = i
        cuts.reverse()

        # trim transition readings (on the ramp towards a neighbour) off each band
        levels = [float(np.median(v[s:e])) for s, e in cuts]

        def is_transition(x, m, neighbour):
            d = x - m
            if abs(d) <= edge_tol:
                return False
            return neighbour is None or np.sign(d) == np.sign(neighbour - m)

        bands = []
        for k, (s, e) in enumerate(cuts):
            before = levels[k - 1] if k > 0 else None
            after = levels[k + 1] if k + 1 < len(cuts) else None
            while e - s > min_keep:
                m = float(np.median(v[s:e]))
                if is_transition(v[s], m, before):
                    s += 1
                elif is_transition(v[e - 1], m, after):
                    e -= 1
                else:
                    break
            bands.append((s, e))
        return bands

    # --- pass / fail --- #
    def check_against_targets(self, values, targets, tolerance, drop_last=True,
                              average=True, **segment_kwargs):
        """
        Split `values` into one band per target (plus the final block when
        `drop_last`, which is then ignored) and check band i against targets[i].
        Every band is assumed to be present, so band i always lines up with targets[i].

        average : if True (default), a band passes when the mean of its readings
                  is within `tolerance` of the target. Its readings are then all
                  marked as failing or all as passing, so the plot colours the
                  band as a whole. If False, every reading must be within tolerance.

        Returns (all_passed, results) with one dict per target.
        """
        values = np.asarray(values, dtype=float)
        n_bands = len(targets) + (1 if drop_last else 0)
        bands = self.segment_bands(values, n_bands, **segment_kwargs)[:len(targets)]

        results = []
        for i, ((s, e), target) in enumerate(zip(bands, targets)):
            block = values[s:e]
            mean = float(np.mean(block))
            if average:
                passed = abs(mean - target) <= tolerance
                bad = np.array([], dtype=int) if passed else np.arange(s, e)
            else:
                bad = np.where(np.abs(block - target) > tolerance)[0] + s
                passed = bad.size == 0

            ignored = any(np.isclose(target, t) for t in IGNORED_TARGETS)
            results.append({
                "block": i,
                "start": s,
                "end": e,                      # exclusive
                "mean": mean,
                "mean_deviation": mean - target,
                "median": float(np.median(block)),
                "target": target,
                "max_deviation": float(np.max(np.abs(block - target))),
                "failing_indices": bad.tolist(),
                "passed": bool(passed),
                "ignored": ignored,            # True -> doesn't affect pass/fail
            })

        all_passed = all(r["passed"] for r in results if not r["ignored"])
        return all_passed, results

    def check_all_sides(self, width_array, targets, tolerance=cutter.ABS_ERROR_MARGIN, average=True,
                        **segment_kwargs):
        """
        width_array : list of per-sample lists, lengths may differ.
        targets     : one list used for every sample, or a list of per-sample lists.
        average     : judge each band on the mean of its readings (default) - see
                      check_against_targets.

        Returns (all_passed, {sample_index: (passed, results)}, tolerance).
        """
        margin = (1 / self.mmum) * cutter.DISC_ERROR_MARGIN
        if tolerance > margin:
            # keep tolerance at the set value
            self.logger.warning(f"Tolerance {tolerance} um is larger than the cutter's error margin {margin:.2f} um")
        else:
            # set tolerance to the cutter's error margin
            tolerance = margin
            self.logger.info(f"Tolerance set to the cutter's error margin {margin:.2f} um")

        per_side = isinstance(targets[0], (list, tuple, np.ndarray))
        out = {}
        for i, side in enumerate(width_array):
            t = targets[i] if per_side else targets
            out[i] = self.check_against_targets(side, t, tolerance=tolerance, average=average,
                                                **segment_kwargs)
        return all(p for p, _ in out.values()), out, tolerance

    # --- plots --- #
    def plot_rows(self, data, labels=None, xlabel="Index", ylabel="GW", title="Validation gw measurements"):
        """Plot each row of a 4 x N array (rows may differ in length) as its own line."""
        save_path = f"{self.log_folder}/validation_graph.png"
        fig, ax = plt.subplots(figsize=(10, 5))
        for i, row in enumerate(data):
            row = np.asarray(row, dtype=float)          # None -> NaN, shown as a gap
            label = labels[i] if labels else f"Row {i + 1}"
            ax.plot(np.arange(len(row)), row, marker=".", label=label)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if title:
            ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend()
        if save_path:
            fig.savefig(save_path, dpi=150)
        return fig, ax

    def plot_results(self, width_array, per_side, tolerance, side_names="1234", removed=None,
                     title=None, save_path=None):
        """
        Plot every sample's readings against its band targets.
        Each band gets its target line and a shaded ±tolerance band over its span,
        plus its mean (green = pass, red = fail). Points in a band take the band's
        colour; trimmed / ignored readings are grey.

        removed : {index: reason} for samples left out of pass/fail - they are
                  still drawn, titled with the reason in grey.
        """
        removed = removed or {}
        n = len(width_array)
        cols = 2 if n > 1 else 1
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(7 * cols, 4.5 * rows), squeeze=False)
        tolerance = round(tolerance, 1)

        for i, values in enumerate(width_array):
            ax = axes[i // cols][i % cols]
            values = np.asarray(values, dtype=float)
            x = np.arange(len(values))
            passed, blocks = per_side[i]
            name = side_names[i] if i < len(side_names) else str(i + 1)

            in_block = np.zeros(len(values), dtype=bool)
            for b in blocks:
                s, e, t = b["start"], b["end"], b["target"]
                in_block[s:e] = True
                ax.fill_between([s - 0.5, e - 0.5], t - tolerance, t + tolerance,
                                color="tab:blue", alpha=0.15, linewidth=0)
                ax.hlines(t, s - 0.5, e - 0.5, colors="tab:blue", linewidth=2)
                ax.text((s + e - 1) / 2, t - tolerance - 1, f"target {t:g}", ha="center",
                        va="top", fontsize=8, color="tab:blue")
                if b.get("ignored"):
                    mc = "tab:orange"
                    label = f"mean {b['mean']:.1f} (not judged)"
                else:
                    mc = "tab:green" if b["passed"] else "tab:red"
                    label = f"mean {b['mean']:.1f}"
                ax.hlines(b["mean"], s - 0.5, e - 0.5, colors=mc, linestyles="--", linewidth=1.5)
                ax.text((s + e - 1) / 2, max(t + tolerance, np.max(values[s:e])) + 1,
                        label, ha="center", va="bottom", fontsize=8, color=mc)

                idx = np.arange(s, e)
                if b.get("ignored"):
                    ax.scatter(idx, values[s:e], c="tab:orange", s=18, zorder=3)
                else:
                    fail = np.isin(idx, b["failing_indices"])
                    ax.scatter(idx[~fail], values[s:e][~fail], c="tab:green", s=18, zorder=3)
                    ax.scatter(idx[fail], values[s:e][fail], c="tab:red", s=18, zorder=3)

            ax.scatter(x[~in_block], values[~in_block], c="lightgrey", s=18, zorder=2)
            ax.plot(x, values, color="grey", linewidth=0.6, alpha=0.5, zorder=1)

            if i in removed:
                ax.set_title(f"Sample {name} — {'PASS' if passed else 'FAIL'} ({removed[i]})",
                             color="dimgrey", fontweight="bold")
                ax.set_facecolor("#f4f4f4")
            else:
                ax.set_title(f"Sample {name} — {'PASS' if passed else 'FAIL'}",
                             color="tab:green" if passed else "tab:red", fontweight="bold")
            ax.set_xlabel("Reading index")
            ax.set_ylabel("Groove width")
            ax.grid(alpha=0.3)

        for j in range(n, rows * cols):
            axes[j // cols][j % cols].axis("off")

        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        handles = [
            Line2D([], [], color="tab:blue", linewidth=2, label="Target"),
            Line2D([], [], color="grey", linestyle="--", linewidth=1.5, label="Band mean"),
            Patch(color="tab:blue", alpha=0.15, label=f"±{tolerance:g} tolerance"),
            Line2D([], [], marker="o", ls="", color="tab:green", label="Band mean within tolerance"),
            Line2D([], [], marker="o", ls="", color="tab:red", label="Band mean out of tolerance"),
            Line2D([], [], marker="o", ls="", color="lightgrey", label="Ignored (transition / final block)"),
        ]
        fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False)
        if title:
            fig.suptitle(title, fontweight="bold")
        fig.tight_layout(rect=(0, 0.08, 1, 1))

        if save_path:
            fig.savefig(save_path, dpi=150)
        return fig

# api = APIRequests("1", "2.1.2")
# mqtt = MQTTClient("1", "2.1.2")
# stop_event = threading.Event()
# logging.basicConfig(
#     level=logging.INFO,
#     format="%(asctime)s %(levelname)s %(name)s: %(message)s",
# )
# logger = logging.getLogger(__name__)
# val = ValidationSide(logger, r"C:\Users\KittyGoodridge\OneDrive - elasticStage\Desktop\Repos\Auto_Cal_Tests\logs\2.1.2_20261109_164748", stop_event, api, mqtt,0.01644 , 0.38334, frame_sink=None)
# pass_or_fail = val.run_validation("2.1.2")
# print(pass_or_fail)
#
# Re-check logged widths without the cutter (paste the width list from the log):
# val = ValidationSide(logger, r"<log folder>", stop_event, None, None, 0.02016852398002579, 0.3493753078873799)
# print(val.analyse_widths([[110.0, 110.1, ...], ...]))