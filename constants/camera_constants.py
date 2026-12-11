N_AVG = 5            # frames in the rolling average
CROP = 200           # ignore this many pixels at each edge of the frame
BAND_UM = 330        # half-height of the analysed band (µm); must exceed one groove pitch
MIN_COVERAGE = 0.5   # fraction of the visible arc a groove must span to be measured

UM_PER_PX = 2.74 / 0.5      # pixel size on the disc (µm)
SECTION_PX = 40            # length of each cross-section along the grooves (px)
CENTRE = [(880, -10_640),
          (13010, -1478)]      # disc centre in pixels (x, y) - found by least-squares intersection of groove normals

# Edge placement (see _grooves_in_section). Wide grooves have a shelf part-way
# down the wall, so the edge is searched for only between the land and the groove.
DETECT_LEVEL = 0.85  # profile below this (land ~1.0) counts as inside a groove
EDGE_LEVEL = 0.92    # treated as land once the profile is back up to this
MAX_WALK = 6         # most px to walk outwards from the groove looking for the land
EDGE_WINDOW = 3      # px searched from the land back towards the groove