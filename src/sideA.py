"""
Live groove width using the Allied Vision (VmbPy) camera code, unchanged.

    python groove_live_av.py 2.5        # cutter number, as used in camera-settings.txt

The manufacturer's Stream.run() is blocking, so it runs in a background
thread. Its frame_callback only keeps the newest frame (converted to
grayscale, which also makes our own copy of the pixels). The main thread
analyses the newest frame each time, so if analysis is slower than the
camera, old frames are skipped instead of building up a delay.

Keys:  q = quit   r = reset (re-scan for the innermost groove)
"""

import logging
import sys
import threading
import time
import json
import os
import csv
import dotenv
import cv2
import numpy as np
from scipy import stats
from datetime import datetime
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from camera.camera_grab import Stream
from camera.gw_analysis_live import GrooveMonitor
from src.api_requests import APIRequests
from src.mqtt_retrieval import MQTTClient
from src.cutter_functions import move_piezo
from src.airtable_retrieval import AirtableReader

from constants import cutter_positioning as cutter
from constants import timeouts as timeouts
from constants import camera_constants as cam_const
from constants import general as gen

# ---- camera reconnect settings (move into camera_constants if you prefer)
CAMERA_START_TIMEOUT_S = 15      # wait this long for the first frame of each attempt
CAMERA_CONNECT_ATTEMPTS = 3      # attempts per connect (start-up, or one reconnect)
CAMERA_RETRY_DELAY_S = 5         # pause between attempts, gives the camera/driver time to release
CAMERA_FRAME_TIMEOUT_S = 5       # backup only: Stream already stops after 2 s without a frame;
                                 # this catches the case where Stream.run() hangs instead
CAMERA_MAX_RECONNECTS = 3        # reconnects allowed per calibration run before giving up
CAMERA_MAX_BLIND_S = 30          # max time cutting without a camera; past this the cutter is stopped

# ---- jump-back guard (move into camera_constants if you prefer)
NEWEST_GROOVE_INNERMOST = True   # newest groove has the smallest radius (matches the "innermost groove" re-scan)
GROOVE_JUMP_BACK_PX = 15         # TUNE: outward radius jump that means "re-locked onto an older groove".
                                 # Set to about half the groove pitch in pixels.
GROOVE_LOST_S = 3                # measuring had started but no valid groove for this long = nothing showing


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
            try:
                self.on_frame(img)
            except Exception:
                self.logger.exception("Camera preview failed")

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


class StaleGrooveCheck:
    """
    Detects when the camera has stopped seeing new grooves, without needing
    a prior grams-per-micron value. Per frame: add() is a list append.
    Per piezo step: one comparison in end_step().
    """

    def __init__(self, logger, min_dw_um=1.0, frac=0.3, r_tol_px=2.0, max_stale_steps=2):
        self.logger = logger
        self.min_dw = min_dw_um          # width change (um) always counted as "real"
        self.frac = frac                 # fraction of slope-predicted change that counts as "changed"
        self.r_tol = r_tol_px            # radius change (px) that counts as "moved"
        self.max_stale = max_stale_steps
        self._r = []                     # groove radius per sample, this step only
        self.prev = None                 # (pos, mean, sd, median_r) of last measured step
        self.good = []                   # (pos, mean) of steps that clearly changed -> slope fit
        self.stale_steps = 0

    def add(self, r):
        if r is not None:
            self._r.append(r)

    def discard(self):
        self._r.clear()

    def _slope(self):
        if len(self.good) < 3:
            return None
        p, w = np.array(self.good).T
        if np.ptp(p) == 0:
            return None
        return np.polyfit(p, w, 1)[0]    # um of width per mm of piezo, from this run

    def end_step(self, pos, vals):
        """vals: the step's 5-frame averages. Returns True if grooves look stale."""
        mean = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        r_med = float(np.median(self._r)) if self._r else None
        self._r.clear()

        stale = False
        if self.prev is None:
            self.good.append((pos, mean))
        else:
            p0, w0, sd0, r0 = self.prev
            dw = abs(mean - w0)
            slope = self._slope()
            if slope is not None:
                threshold = self.frac * abs(slope * (pos - p0))
                basis = f"expected ~{abs(slope * (pos - p0)):.2f} um from run slope"
            else:
                threshold = max(sd, sd0, self.min_dw)
                basis = f"noise threshold {threshold:.2f} um"

            width_stuck = dw < threshold
            pos_stuck = (r_med is not None and r0 is not None and abs(r_med - r0) < self.r_tol)

            if width_stuck and pos_stuck:
                self.stale_steps += 1
                self.logger.warning(
                    "Groove may be stale: piezo %.2f->%.2f, width change %.2f um (%s), "
                    "radius change %.1f px [%d/%d]",
                    p0, pos, dw, basis, abs(r_med - r0), self.stale_steps, self.max_stale)
            else:
                self.stale_steps = 0
                if not width_stuck:
                    self.good.append((pos, mean))
            stale = self.stale_steps >= self.max_stale

        self.prev = (pos, mean, sd, r_med)
        return stale


    
class CalibrationSide:
    def __init__(self, logger, log_folder, stop_event, api, mqtt, change_in_diamond_length, frame_sink=None, new_drop_in = None):
        self.logger = logger
        self.log_folder = log_folder
        self.stop_event = stop_event
        self.api = api
        self.mqtt = mqtt
        self.change_in_diamond_length = change_in_diamond_length
        self.new_drop_in = new_drop_in
        self.frame_sink = frame_sink      # called with each annotated BGR frame for display
        self.stale = StaleGrooveCheck(self.logger)
        self._preview_text = None         # live feed text while not measuring; None while measuring
        self._last_preview = 0.0


    def save_samples(self, samples):
        path = Path(self.log_folder) / f"groove_piezo_{datetime.now():%Y%m%d_%H%M%S}.csv"
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time_s", "step", "piezo_pos", "groove", "average_5_um", "width_um"])
            w.writerows(samples)
        self.logger.info("Saved %d samples to %s", len(samples), path)
        return path


    def show(self, frame, mon, text):
        disp = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        if mon.r_lock is not None:           # red line along the measured groove
            pts = np.stack([mon.centre[0] + mon.r_lock * mon.cosT,
                            mon.centre[1] + mon.r_lock * mon.sinT], 1)
            pts = pts[(pts[:, 0] >= 0) & (pts[:, 0] < disp.shape[1]) &
                    (pts[:, 1] >= 0) & (pts[:, 1] < disp.shape[0])]
            if len(pts) > 1:
                cv2.polylines(disp, [pts.astype(np.int32)], False, (0, 0, 255), 3)
        s = min(1.0, 1280 / disp.shape[1])
        if s < 1:
            disp = cv2.resize(disp, None, fx=s, fy=s)
        cv2.putText(disp, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        if self.frame_sink is not None:
            self.frame_sink(disp)

    def show_plain(self, frame, text):
        """Display a frame with a status line only - nothing is measured."""
        if self.frame_sink is None:
            return
        s = min(1.0, 1280 / frame.shape[1])
        small = cv2.resize(frame, None, fx=s, fy=s) if s < 1 else frame
        disp = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR) if small.ndim == 2 else small.copy()
        cv2.putText(disp, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
        self.frame_sink(disp)

    def set_preview(self, text):
        """Show the live camera feed with `text` while not measuring, or pass None
        while measuring (the measuring loop then draws the annotated frames)."""
        self._preview_text = text

    def _preview(self, img):
        """Camera-thread callback: displays frames (about 10 a second) while a
        preview text is set. Doesn't touch the frames the measuring loop reads."""
        text = self._preview_text
        if text is None or self.frame_sink is None:
            return
        now = time.monotonic()
        if now - self._last_preview < 0.1:
            return
        self._last_preview = now
        self.show_plain(img, text)

    def run_showing(self, text, fn=None, seconds=0.0):
        """
        Run fn() (e.g. a piezo move, which blocks), then wait `seconds`, with the
        live feed showing `text`. Grooves are not measured during this.
        """
        self.set_preview(text)
        if fn is not None:
            fn()
        end = time.monotonic() + seconds
        while time.monotonic() < end and not self.stop_event.is_set():
            time.sleep(min(0.05, max(end - time.monotonic(), 0.0)))

    def calculate_drop_in_pos(self, default_piezo_pos, grams_per_micron, default_groove_width, change_in_diamond_length):
        """
        Calculates a safe drop in position based on the change in diamond length from the previous calibration
        """
        #determine the linear relationship
        y_int = float(default_piezo_pos) - (float(grams_per_micron) * float(default_groove_width))

        #shift it based on the diamond length
        y_int_new = y_int + change_in_diamond_length

        #find piezo pos at 90 micron
        piezo_position = (grams_per_micron*cutter.DROP_IN_AIM) + y_int_new

        return piezo_position

    def wait_for(self, condition, description, api,  timeout=timeouts.STATE_TIMEOUT, poll=0.1):
        """
        Poll `condition()` until it returns True, or raise TimeoutError
        if it hasn't happened within `timeout` seconds.
        """
        deadline = time.monotonic() + timeout
        while not condition():
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"Timed out after {timeout}s waiting for: {description} "
                    f"(packml_state={api.get('packml_state')}, "
                    f"packml_mode={api.get('packml_mode')})"
                )
            time.sleep(poll)

    def run_calibration(self, cutter_no, first_after_diamond_change):

        dotenv.load_dotenv()

        stop = self.stop_event
        latest = LatestFrame()
        camera = CameraRunner(self.logger, cutter_no, latest, join_timeout=15.0,
                              on_frame=self._preview)
        self.csv_path = None

        #rehome the piezo pre calibration
        self.logger.info("Rehoming the piezo motor")
        self.api.set("piezo_cmd_id", 1)
        time.sleep(15)
        self.logger.info("Rehoming the piezo complete")

        
        #1. collect previous config information
        config = self.api.get("config")
        grams_per_micron = float(config["HEAD_DROP_AND_CALIBRATION_CFG_GRAMS_PER_MICRON"])
        default_headweight = float(config["HEAD_DROP_AND_CALIBRATION_CFG_DEFAULT_WEIGHT"])
        default_groove_width = float(config["HEAD_DROP_AND_CALIBRATION_CFG_DEFAULT_WIDTH"])
        original_head_drop_pos = float(config["PROCESS_POSITIONS_HEADDROPPOSITION"])
        default_piezo_pos = self.mqtt.monitor("piezo_default_pos")
        self.logger.info(f"Original Config Retrieved: \n mm/um:{grams_per_micron} \n Default piezo pos: {default_piezo_pos} \n Default GW: {default_groove_width}")

        #2. find new drop in piezo position based on change in diamond length and previous calibration
            #validate diamond length
        if abs(self.change_in_diamond_length) > 3:
            raise RuntimeError(f"Change in diamond length is {self.change_in_diamond_length} mm "
                               "(more than 3 mm) - investigate before calibrating")
        self.logger.info(f"Change in diamond length from previous calibration: {self.change_in_diamond_length}")

        if self.new_drop_in != None:
            drop_in_piezo_pos = self.new_drop_in
            self.logger.info(f"Drop in piezo position: {round(drop_in_piezo_pos, 2)}\n"
                             f"Decided based on manual adjustment that was made")

        else:
            if first_after_diamond_change:

                drop_in_piezo_pos = self.calculate_drop_in_pos(default_piezo_pos, grams_per_micron,default_groove_width, self.change_in_diamond_length)
                drop_in_piezo_pos = round(drop_in_piezo_pos, 2)
                self.logger.info(f"Drop in piezo pos decided: {round(drop_in_piezo_pos, 2)}"
                                f"Drop in position estimated from change in diamond length")

                if (drop_in_piezo_pos < cutter.PIEZO_LOWER_LIMIT) or (drop_in_piezo_pos > cutter.PIEZO_UPPER_LIMIT):
                    self.logger.info("Drop in piezo position is out of range, reverting to default")
                    drop_in_piezo_pos = gen.DEFAULT_DROP_IN_PIEZO_POS
            else:
                self.logger.info("Calibration is not the first after a diamond change, using default drop in piezo position")
                drop_in_piezo_pos = gen.DEFAULT_DROP_IN_PIEZO_POS


        #3. start camera - retried, and done before changing anything on the cutter
        if not camera.connect(abort=stop):
            raise RuntimeError(f"Camera did not start after {camera.max_attempts} attempts "
                               f"({camera.last_error!r}) - cutter left unchanged")
        self.logger.info("Camera running")
        self.set_preview("preparing cutter - not measuring")   # live feed from here on

        samples = []                      # rows: time, step, piezo_pos, groove, average, width

        try:
            #4. start cutter into setup mode 

                #check that there is a disc present
            if not self.mqtt.monitor("record_present"):
                raise RuntimeError("No disc present - cannot start calibration")
            
                #set new head drop position
            self.api.set("head_drop_pos", cutter.DROPIN_PITCH)
            self.logger.info(f"Drop in pitch set from {original_head_drop_pos} to {cutter.DROPIN_PITCH}")

                #check if cutter is stopped
            if self.api.get("packml_state") != 2:
                self.api.command("stop")
                self.wait_for(lambda: self.api.get("packml_state") == 2, "cutter to stop", self.api)

                #put cutter into setup mode
            if self.api.get("packml_mode") != 6:
                self.api.command("mode_setup")
                self.wait_for(lambda: self.api.get("packml_mode") == 6, "setup mode", self.api)
            else:
                self.logger.info("Cutter already in setup mode")

                #reset the cutter
            self.api.command("reset")
            self.logger.info(f"Cutter resetting")
            self.wait_for(lambda: self.api.get("packml_state") == 4, "reset to finish (IDLE)", self.api)
            self.logger.info("Cutter reset")

                # move piezo to starting position post cut
            self.logger.info(f"Moving piezo to starting position: {round(drop_in_piezo_pos, 2)}")
            self.run_showing(f"moving piezo to {drop_in_piezo_pos:.2f} - not measuring",
                             lambda: move_piezo(self.api, self.mqtt, drop_in_piezo_pos))
            self.logger.info(f"Piezo moved to starting pos")

                #start the cutter
            self.set_preview("cutter starting - not measuring")
            self.api.command("start")
            self.logger.info("Starting cutter")


                #starting cut
            self.api.set("setup_cut", True)
            self.logger.info("Starting setup cut")
            self.logger.info("Setup cut has started")


                #wait until headdrop reaches correct position
            while float(self.mqtt.monitor("head_pos")) > cutter.DROPIN_PITCH:
                if stop.is_set():
                    return
                self.run_showing("waiting for head to reach cutting position",
                                 seconds=0.1)   # same 0.1 s polling as before
            self.logger.info("Head has reached cutting position")
            t_head = time.perf_counter()      # start of the NO_GROOVE_S window


            # check if piezo is at the correct starting position, if not move it there
            self.run_showing(f"moving piezo to {drop_in_piezo_pos:.2f} - not measuring",
                             lambda: move_piezo(self.api, self.mqtt, drop_in_piezo_pos))
            self.logger.info(f"(2) Piezo moved to starting pos")

            #4. start analysis
                #wait for cut to reach the camera
            self.run_showing("waiting for the cut to reach the camera - not measuring",
                             seconds=cutter.DELAY_CUT_TO_FRAME)
                #start analysis of frames
            if cutter_no[0:1] == "1":
                i = 0
            else:
                i = 1
            c = cam_const.CENTRE[i]
            mon = GrooveMonitor(c)
            analysed = 0

            t_start = time.perf_counter()

            def move_and_wait(api, mqtt, pos):
                """Move the piezo, wait DELAY_CUT_TO_FRAME, then start fresh at the new position.
                The camera feed keeps being displayed meanwhile, but nothing is measured."""
                nonlocal last_frame_t
                self.logger.info("moving piezo to %s", pos)
                self.run_showing(f"moving piezo to {pos:.2f} - not measuring",
                                 lambda: move_piezo(api, mqtt, pos))
                self.run_showing(f"piezo {pos:.2f}: waiting for the cut to reach the camera",
                                 seconds=cutter.DELAY_CUT_TO_FRAME)
                latest.get(timeout=0)         # drop the frame captured before/while moving
                mon.recent.clear()            # 5-frame average only uses frames after the move
                last_frame_t = time.perf_counter()   # time spent moving isn't a camera stall
                self.set_preview(None)        # measuring again: the loop draws the frames
                return time.perf_counter()    # time we arrived at this position + MEASURE_S
                
            pos = round(float(self.mqtt.monitor("piezo_actual")), 2)
            step = 0
            endflag = False
            moving_heavier = True
            moving_lighter = False
            window_end = None                 # set when the first full 5-frame average arrives
            pos_start = time.perf_counter()
            last_width = None                 # last single-frame width that wasn't a heavy-limit hit
            last_width_t = None
            initial_phase = True              # until the first position finishes measuring (or a heavy-limit hit)
            groove_seen = False               # any groove width seen since the head reached cutting position
            no_groove_bumped = False          # the NO_GROOVE_STEP increase is only done once
            last_frame_t = time.perf_counter()
            r_newest = None                   # radius of the newest (innermost) groove seen so far
            last_valid_t = None               # last time a groove passed the jump-back guard
            jump_logged = False

            self.set_preview(None)            # measuring from here: the loop draws the frames
            while not stop.is_set():
                frame = latest.get(timeout=0.5)
                if frame is None:
                    stalled = time.perf_counter() - last_frame_t > CAMERA_FRAME_TIMEOUT_S
                    if camera.alive() and not stalled:
                        continue

                    # ---- camera died or stopped sending frames: reconnect.
                    #      The piezo is NOT moved while blind, and the groove width is not
                    #      being checked, so the time allowed is capped by CAMERA_MAX_BLIND_S.
                    reason = repr(camera.error) if camera.error else (
                        f"no frames for {CAMERA_FRAME_TIMEOUT_S} s" if stalled else "camera thread ended")
                    if camera.reconnects >= CAMERA_MAX_RECONNECTS:
                        raise RuntimeError(f"Camera lost ({reason}) and already reconnected "
                                           f"{camera.reconnects} times this run - stopping")
                    camera.reconnects += 1
                    self.logger.warning("Camera lost at piezo %s (%s) - reconnecting (%d/%d), "
                                        "cutter keeps running for up to %d s",
                                        pos, reason, camera.reconnects, CAMERA_MAX_RECONNECTS,
                                        CAMERA_MAX_BLIND_S)
                    t_lost = last_frame_t
                    if not camera.connect(abort=stop, max_time_s=CAMERA_MAX_BLIND_S):
                        if stop.is_set():
                            break
                        raise RuntimeError(f"Camera reconnect failed ({camera.last_error!r}) - stopping")

                    # Carry on where it left off: same step, same samples, same groove lock
                    # in `mon`. Only the clocks are paused, by pushing them forward by the
                    # time the camera was down, so blind time doesn't count towards the
                    # measuring window or the groove timeouts.
                    now_t = time.perf_counter()
                    blind = now_t - t_lost
                    pos_start += blind
                    if window_end is not None:
                        window_end += blind
                    if not groove_seen:
                        t_head += blind
                    if last_valid_t is not None:
                        last_valid_t += blind
                    last_frame_t = now_t
                    self.logger.info("Camera reconnected after %.1f s - continuing at piezo %s "
                                     "on the same groove", blind, pos)
                    continue

                last_frame_t = time.perf_counter()
                t0 = time.perf_counter()
                res = mon.update(frame)
                ms = (time.perf_counter() - t0) * 1000
                analysed += 1
                now_t = time.perf_counter()

                # ---- jump-back guard. The newest groove is the innermost, so the measured
                #      radius should only ever move one way. When the newest groove gets too
                #      light to find, the monitor can re-lock onto an older groove further
                #      out: the red line jumps back. That older groove's width is NOT the
                #      current cut, so treat the frame as "no groove" instead of measuring it.
                r = mon.r_lock
                jumped_back = False
                if res["width"] is not None and r is not None:
                    if r_newest is None:
                        outward = 0.0
                    elif NEWEST_GROOVE_INNERMOST:
                        outward = r - r_newest    # older grooves are further out
                    else:
                        outward = r_newest - r
                    if outward > GROOVE_JUMP_BACK_PX:
                        jumped_back = True
                        res = {**res, "width": None}
                        mon.recent.clear()        # keep the old groove out of the 5-frame average
                        if not jump_logged:
                            self.logger.warning("Groove jumped back %.0f px to an older groove at piezo %s "
                                                "- ignoring it (newest groove probably too light to see)",
                                                outward, pos)
                            jump_logged = True
                    else:
                        if r_newest is None:
                            r_newest = r
                        else:
                            r_newest = min(r_newest, r) if NEWEST_GROOVE_INNERMOST else max(r_newest, r)
                        last_valid_t = now_t
                        jump_logged = False

                # ---- measuring had started here, but no valid groove since: nothing measurable
                #      is showing any more (gone too light, or jumped back for too long).
                #      Finish with the data collected so far; `finally` stops the cutter.
                if window_end is not None:
                    since = now_t - max(last_valid_t or pos_start, pos_start)
                    if since > GROOVE_LOST_S:
                        self.logger.warning("No valid groove for %.1f s at piezo %s - nothing measurable "
                                            "showing, finishing with collected data", since, pos)
                        endflag = True
                        moving_lighter = moving_heavier = False
                        break

                width = res["width"]
                if width is not None:
                    groove_seen = True

                # ---- no groove within NO_GROOVE_S of the head reaching cutting position:
                #      increase the piezo by NO_GROOVE_STEP (capped at PIEZO_UPPER_LIMIT), once
                if not groove_seen and not no_groove_bumped and now_t - t_head > timeouts.NO_GROOVE_S:
                    no_groove_bumped = True
                    current_pos = float(self.mqtt.monitor("piezo_actual"))
                    new_pos = min(current_pos + cutter.NO_GROOVE_STEP, cutter.PIEZO_UPPER_LIMIT)
                    if new_pos > current_pos:
                        self.logger.warning("No groove seen %.0f s after head reached cutting position - "
                                            "increasing piezo %.2f -> %.2f", timeouts.NO_GROOVE_S, current_pos, new_pos)
                        step += 1
                        pos_start = move_and_wait(self.api, self.mqtt, new_pos)
                        window_end = None
                        last_width = None
                        pos = round(new_pos, 2)
                        self.logger.info("Drop-in piezo position updated %.2f -> %.2f",
                                         drop_in_piezo_pos, new_pos)
                        drop_in_piezo_pos = new_pos
                    else:
                        self.logger.warning("No groove seen %.0f s after head reached cutting position, "
                                            "piezo already at %.2f - not increasing", timeouts.NO_GROOVE_S, current_pos)
                    continue

                # ---- heavy limit: merged grooves (width nearly doubles quickly) or width over MAX_SAFE_GW.
                #      Treated the same as reaching PIEZO_UPPER_LIMIT: go back to the drop-in position
                #      minus HEAVY_STEP and carry on in the lighter direction.
                heavy_reason = None
                if width is not None:
                    if (last_width is not None
                            and now_t - last_width_t <= cutter.MERGE_WINDOW_S
                            and width >= last_width * cutter.MERGE_RATIO):
                        heavy_reason = (f"merged groove detected ({last_width:.1f} -> {width:.1f} um "
                                        f"in {now_t - last_width_t:.2f} s)")
                    elif width > cutter.MAX_SAFE_GW_CUT:
                        heavy_reason = f"unsafe heavy groove width: {width:.1f} um"
                    else:
                        last_width, last_width_t = width, now_t

                if heavy_reason is not None:
                    self.logger.warning("%s at piezo %s - treating as heavy limit", heavy_reason, pos)
                    initial_phase = False
                    moving_heavier = False
                    moving_lighter = True
                    current_pos = float(self.mqtt.monitor("piezo_actual"))
                    # back to the drop-in position minus one step; if already at or below that, one step lighter
                    new_pos = min(drop_in_piezo_pos, current_pos) - cutter.HEAVY_STEP
                    step += 1                 # samples after this belong to the new position
                    if new_pos <= cutter.PIEZO_LOWER_LIMIT:
                        self.logger.warning("cannot back off below %.2f (target %.2f) - stopping",
                                            cutter.PIEZO_LOWER_LIMIT, new_pos)
                        endflag = True
                        break
                    pos_start = move_and_wait(self.api, self.mqtt, new_pos)
                    window_end = None
                    last_width = None         # don't compare against widths from the old position
                    pos = round(new_pos, 2)
                    continue                  # don't record the merged / over-limit frame

                # ---- too light while still on the first position: go heavier by HEAVY_STEP instead of stopping
                if initial_phase and width is not None and width < cutter.MIN_SAFE_GW:
                    current_pos = float(self.mqtt.monitor("piezo_actual"))
                    new_pos = min(current_pos + cutter.HEAVY_STEP, cutter.PIEZO_UPPER_LIMIT)
                    if new_pos <= current_pos:
                        self.logger.warning("Light groove width %.1f um at piezo %.2f, already at upper limit "
                                            "- stopping cutter", width, current_pos)
                        endflag = True
                        self.api.command("stop")
                        self.wait_for(lambda: self.api.get("packml_state") == 2, "cutter to stop", self.api)
                        break
                    self.logger.warning("Light groove width %.1f um on first position - increasing piezo "
                                        "%.2f -> %.2f", width, current_pos, new_pos)
                    step += 1
                    pos_start = move_and_wait(self.api, self.mqtt, new_pos)
                    window_end = None
                    last_width = None
                    pos = round(new_pos, 2)
                    self.logger.info("Drop-in piezo position updated %.2f -> %.2f",
                                     drop_in_piezo_pos, new_pos)
                    drop_in_piezo_pos = new_pos
                    continue                  # don't record the too-light frame

                
                # ---- unsafe light groove (after the first position): stop the cutter straight
                #      away and finish with the data collected so far. Logged once; the light
                #      frame isn't recorded, and an unfinished step at this position is dropped.
                if width is not None and width < cutter.MIN_SAFE_GW:
                    self.logger.warning("Unsafe light groove width %.1f um at piezo %s - stopping the "
                                        "cutter and finishing with the data collected so far", width, pos)
                    try:
                        self.api.command("stop")   # at once; `finally` waits for it to stop
                    except Exception:
                        self.logger.exception("Could not send stop - `finally` will retry")
                    n_partial = sum(1 for s in samples if s[1] == step)
                    if 0 < n_partial < cutter.MIN_SAMPLES:
                        samples = [s for s in samples if s[1] != step]
                        self.logger.info("Dropped %d samples from the unfinished step at piezo %s",
                                         n_partial, pos)
                    endflag = True
                    moving_lighter = moving_heavier = False
                    break

                # ---- record; the measuring clock only starts once a groove is being measured
                if res["n"] == cam_const.N_AVG and res["width"] is not None:
                    if window_end is None:
                        window_end = now_t + cutter.MEASURE_S
                        self.logger.info("Groove found at piezo %s, measuring for %.1f s", pos, cutter.MEASURE_S)
                    samples.append((round(now_t - t_start, 3), step, pos, res["groove"],
                                    res["average"], res["width"]))
                    self.stale.add(r)         # was never called before, so the radius check never ran
                n_here = sum(1 for s in samples if s[1] == step)

                if window_end is None:
                    if now_t - pos_start > timeouts.GROOVE_TIMEOUT_S:
                        raise RuntimeError(f"No groove measured at piezo {pos} within "
                                        f"{timeouts.GROOVE_TIMEOUT_S} s - stopping without moving further")
                    status = f"piezo: {pos}mm: waiting for groove ({now_t - pos_start:.0f} s)"
                else:
                    status = f"piezo: {pos}mm"

                # ---- move on only after the full window AND enough samples
                if window_end is not None and now_t >= window_end and n_here >= cutter.MIN_SAMPLES:
                    vals = np.array([s[4] for s in samples if s[1] == step])
                    if len(vals):
                        self.logger.info("piezo %s: %d samples, mean %.2f um, sd %.2f um",
                                    pos, len(vals), vals.mean(), vals.std(ddof=1) if len(vals) > 1 else 0.0)
                        if self.stale.end_step(pos, vals):
                            self.logger.info("It appears that the groove width has stopped changing with piezo position \n"
                                             "Grooves have travelled off screen - continuing with collected data")
                            endflag = True
                            moving_lighter = False
                            moving_heavier = False
                    else:
                        self.logger.warning("piezo %s: no complete 5-frame averages recorded", pos)
                    step += 1
                    initial_phase = False
                    if endflag:
                        self.logger.info("piezo sequence complete")
                        break

                    if moving_heavier:
                        new_pos = float(self.mqtt.monitor("piezo_actual")) + 0.2
                        if new_pos >= cutter.PIEZO_UPPER_LIMIT:
                            self.logger.info("Reached heaviest possible piezo position")
                            moving_lighter = True
                            moving_heavier = False
                        else:
                            pos_start = move_and_wait(self.api, self.mqtt, new_pos)
                            window_end = None
                            last_width = None
                    
                    if moving_lighter:
                        current_pos = float(self.mqtt.monitor("piezo_actual"))
                        if current_pos > drop_in_piezo_pos:
                            #initial movement from moving heavier to moving lighter
                            #first move to default pos -0.2
                            new_pos = drop_in_piezo_pos - 0.2
                        else:
                            new_pos = current_pos - 0.2
                        
                        if new_pos <= cutter.PIEZO_LOWER_LIMIT:
                            self.logger.info("reached lightest default piezo position")
                            moving_lighter = False
                            endflag = True
                            break
                            
                        else:
                            pos_start = move_and_wait(self.api, self.mqtt, new_pos)
                            window_end = None
                            last_width = None
                    #for logging purposes
                    pos = round(new_pos, 2)
                    continue

                # ---- display
                if jumped_back:
                    reading = "groove lost - ignoring older groove"
                elif res["n"] < cam_const.N_AVG:
                    reading = "waiting for 5 frames"
                else:
                    now = "--" if res["width"] is None else f"{res['width']:.1f}"
                    reading = (f"Groove {res['groove']} average {res['n']}/{cam_const.N_AVG}) {res['average']:.1f} um")
                text = f"{status} | {reading}"
                if analysed % 15 == 0:
                    self.logger.info("%s  (frames: %d received, %d analysed)", text, latest.received, analysed)

                self.show(frame, mon, text)

        except KeyboardInterrupt:
            pass
        finally:
            self.set_preview("stopping cutter - not measuring")
            stop.set()
            self.api.command("stop")
            self.wait_for(lambda: self.api.get("packml_state") == 2, "cutter stopped", self.api)

            
            #reset the cutter
            self.api.command("reset")
            self.logger.info(f"Cutter resetting")
            self.wait_for(lambda: self.api.get("packml_state") == 4, "reset to finish (IDLE)", self.api)
            self.logger.info("Cutter reset")

            camera.stop()                     # logs an error if the camera isn't released
            if samples:
                self.csv_path = self.save_samples(samples)
                
            #resets the headdrop position to original collected from config before closing
            self.api.set("head_drop_pos", original_head_drop_pos)

        return self.csv_path


# if __name__ == "__main__":
#     CUTTER_NO = "3.2.2"     # <- edit here
#     FACTORY_ID = "1"        # <- edit here
#     main(CUTTER_NO, FACTORY_ID)