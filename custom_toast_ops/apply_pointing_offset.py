
def apply_pointing_offset(job, otherargs, runargs, data):
    """Apply pointing offset to the data.

    Args:
        job (namespace):  The configured operators and templates for this job.
        otherargs (namespace):  Other commandline arguments.
        runargs (namespace):  Job related runtime parameters.
        data (Data):  The data container.

    Returns:
        None

    """
    log = toast.utils.Logger.get()
    log.debug("HENRY CHECKPOINT: Inside apply_pointing_offset function (sotodlib/toast/workflows/pointing.py line 220)")

    # Configured operators for this job
    job_ops = job.operators
    if not job_ops.pointing_offset.enabled:
        log.debug("HENRY CHECKPOINT: workflows/pointing line 227 Pointing offset operator is DISABLED. Skipping pointing offset operator.")
        return

    job_ops.pointing_offset.boresight_azel = defaults.boresight_azel
    job_ops.pointing_offset.boresight_radec = defaults.boresight_radec
    # We don't want to overwrite the original boresight as the original boresight is what
    # is used for the mapmaking (if we were to overwrite it, the mapmaking would 
    # assume our pointing offset in its pointing matrix effectively nullifying this pointing offset).
    # This is only true since we are trying to model the case of an 'unknown' pointing offset.
    job_ops.pointing_offset.boresight_azel_out = "boresight_azel_offset" 
    job_ops.pointing_offset.boresight_radec_out = "boresight_radec_offset"

    # Apply the pointing offset operator to the data
    job_ops.pointing_offset.apply(data)

    # Reroute the simulations through the offset boresight
    job_ops.det_pointing_radec_sim.boresight = "boresight_radec_offset"
    job_ops.det_pointing_azel_sim.boresight = "boresight_azel_offset"
    job_ops.det_pointing_radec_sim.enabled = True
    job_ops.det_pointing_azel_sim.enabled = True
