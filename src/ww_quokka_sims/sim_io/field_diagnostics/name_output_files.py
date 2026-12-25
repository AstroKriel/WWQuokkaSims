## { MODULE

##
## === FUNCTIONS
##


def make_settings_tag(
    *,
    amr_level: int | None,
    num_bins: int | None = None,
) -> str:
    """
    Return the end of an output file name: the settings that change the result saved in the file.

    Saved results are reused whenever a file with the expected name exists, so a setting that is missing
    from the name lets a run pick up a result that was computed with another value of it. Pass `None` for
    a setting that the result does not depend on. What the pressure was computed from is recorded inside the file
    instead; see `check_saved_results`.
    """
    settings_tag = ""
    if amr_level is not None:
        settings_tag += f"-amr_level={amr_level}"
    if num_bins is not None:
        settings_tag += f"-num_bins={num_bins}"
    return settings_tag


## } MODULE
