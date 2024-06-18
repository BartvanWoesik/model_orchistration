import subprocess


def get_git_commit_message():
    """
    Retrieves the commit message of the latest git commit.

    Returns:
        str: The commit message of the latest git commit.
             If unable to retrieve the commit message, returns "Unable to retrieve git commit message".
    """
    try:
        commit_message = (
            subprocess.check_output(["git", "log", "-1", "--pretty=%B"])
            .decode()
            .strip()
        )
        return commit_message
    except subprocess.CalledProcessError:
        return "Unable to retrieve git commit message"
