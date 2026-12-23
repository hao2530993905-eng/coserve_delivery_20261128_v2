"""Resolve explicitly selected trajectory formats."""
import gemini_trajectory
import trajectory


def get_format(name: str):
    """Return the selected parser, context builder and output verifier."""
    if name == "claude":
        return trajectory
    if name == "gemini":
        return gemini_trajectory
    raise ValueError(f"Unsupported trajectory format: {name}; choose claude or gemini")


def contains_trajectory(directory):
    """Recognize candidate tasks so choosing the wrong format produces a visible error."""
    return (any(directory.glob("turn_*.stream.jsonl"))
            or (directory / gemini_trajectory.MASKED_NAME).is_file()
            or (directory / "raw_trajectory.json").is_file())
