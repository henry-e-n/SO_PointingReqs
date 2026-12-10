# %%
import numpy as np
import matplotlib.pyplot as plt
from pspy import so_map, so_window, so_mcm, sph_tools, so_spectra, pspy_utils
import os
plt.style.use("/shared_home/henachman/.matplotlib/stylelib/HNCustomMono.mplstyle")
# %%
# Load the spectra from the data file
path_to_tests = "/shared_home/henachman/data/sim_outputs/CMB/BigSquare"
# spec_files = [
#     "/shared_home/henachman/home/SO_PointingReqs/powerspectra/BigSquare_lruK_day1_f090_261113_213800/spectra_split_0xsplit_0_run_HEALPIX.dat",
#     "/shared_home/henachman/home/SO_PointingReqs/powerspectra/BigSquare_lruK_day1_jitter30_f090_261113_213827/spectra_split_0xsplit_0_run_HEALPIX.dat",
#     ]

directories = [
    item for item in os.listdir(path_to_tests)
    if os.path.isdir(os.path.join(path_to_tests, item))
]

print(directories)

spec_files = [
    os.path.join(path_to_tests, item, "ps_output", "spectra_split_0xsplit_0_run_HEALPIX.dat") for item in directories
    if os.path.exists(os.path.join(path_to_tests, item, "ps_output", "spectra_split_0xsplit_0_run_HEALPIX.dat"))
]

print(spec_files)
# %%
labels = directories
clfile = "/shared_home/henachman/home/software/pspy/tutorials/data/bode_almost_wmap5_lmax_1e4_lensedCls_startAt2.dat"
test_dir = "/shared_home/henachman/home/SO_PointingReqs/powerspectra"

lmax=3000


l, ps_theory = pspy_utils.ps_lensed_theory_to_dict(clfile, "Dl", lmax=lmax)
# ps_theory_b = so_mcm.apply_Bbl(Bbl, ps_theory, spectra=spectra)


# %%
spectra = "TT"
plt.figure(figsize=(10,8))

for c, spec_file in enumerate(spec_files):
    lb, Db_spec = so_spectra.read_ps(spec_file)
    plt.plot(lb, Db_spec, label = labels[c])
    # plt.plot(lb, ps_theory_b[f], color="lightblue", label="binned theory")
plt.plot(l, ps_theory[spectra], color="grey", label="theory")
plt.ylabel(r"$D^{%s}_{\ell}$" % spectra, fontsize=20)
plt.xlabel(r"$\ell$", fontsize=20)
plt.legend()
plt.xlim(1000, 3000)
plt.semilogy() #ylim(0, 2000)
plt.savefig("%s/TTspectra_zoomview.png" % (test_dir), bbox_inches="tight")
plt.show()
plt.clf()
plt.close()

# %%
