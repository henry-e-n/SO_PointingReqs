# %%

import numpy as np
import toast


# %%

# Start by making a fake focalplane
from toast.instrument_sim import (
    fake_hexagon_focalplane,
    plot_focalplane,
)

focalplane_pixels = 7 # (hexagonal, pixel zero at center)
field_of_view = 10.0 * u.degree
sample_rate = 10.0 * u.Hz

focalplane = fake_hexagon_focalplane(
    n_pix=focalplane_pixels,
    width=field_of_view,
    sample_rate=sample_rate,
    epsilon=0.0,
)

# Make a fake telescope
telescope = toast.Telescope(name="fake", focalplane=focalplane, site=toast.SpaceSite(name="L2"))

# Make an empty observation

samples = 10

ob = toast.Observation(
    toast.Comm(),
    telescope, 
    name="2020-07-31_A", 
    n_samples=samples
)

# Add some pointing data
ob.detdata.create("pointing", sample_shape=(4,), dtype=np.float32)

# Apply the default pointing operator
det_point_azel = toast.ops.PointingDetectorSimple(
    boresight=defaults.boresight_azel,
    quats="quats_azel"
)

print(det_point_azel)

det_point_radec = toast.ops.PointingDetectorSimple(
    boresight=defaults.boresight_radec,
    quats="quats_radec"
)


# Apply the jitter operator


