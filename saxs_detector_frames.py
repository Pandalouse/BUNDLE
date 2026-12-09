"""Read EDF and individual Lima HDF5 detector frames."""

from contextlib import contextmanager


def lima_dataset(source):
    """Resolve the local image stack used by a standalone Lima detector file."""
    import h5py

    data = source.get("/entry_0000/measurement/data")
    if (not isinstance(data, h5py.Dataset) or data.file.id != source.id
            or data.is_virtual or data.external or data.ndim != 3 or not data.size):
        raise ValueError(f"{source.filename}: choose an individual Lima detector file with stored frames.")
    return data


@contextmanager
def open_detector_frames(path):
    """Yield the frame count and a reader for one frame at a time."""
    if path.suffix.lower() == ".h5":
        import h5py

        with h5py.File(path, "r") as source:
            data = lima_dataset(source)
            yield data.shape[0], data.__getitem__
        return

    import fabio

    with fabio.open(str(path)) as image:
        def read_frame(index):
            return (image.getframe(index) if image.nframes > 1 else image).data

        yield image.nframes, read_frame
