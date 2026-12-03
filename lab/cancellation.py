class ProcessingCancelled(Exception):
    """A requested cancellation is not an inference failure."""


def check_cancel(cancel):
    if cancel is not None and cancel.is_set():
        raise ProcessingCancelled("用户取消处理")
