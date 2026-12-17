
import functools
import logging
import time


logger = logging.getLogger("gradio_chat")


def timeit(func=None, *, log_level=logging.INFO):

    def decorator(fn):

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):

            started = time.perf_counter()

            try:
                return fn(*args, **kwargs)

            finally:
                elapsed = time.perf_counter() - started

                logger.log(
                    log_level,
                    "%s completed in %.3fs",
                    fn.__qualname__,
                    elapsed,
                )

        return wrapper

    if func is None:
        return decorator

    return decorator(func)
