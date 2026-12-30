"""One host staging path for registered CPU slots and portable worker outputs."""


def push_row(destination, source):
    """Enqueue on the current stream after the caller has ordered producer completion."""
    from exllamav3.ext import exllamav3_ext as ext
    ext.cuda_memcpy_async(destination.data_ptr(), source.data_ptr(), destination.nbytes, 1)
