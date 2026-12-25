"""Reading the downloaded CSV files (plain or gzip-compressed) in chunks."""
from pathlib import Path

import pandas as pd


class CsvFolder:
    """Finds `<name>.csv` or `<name>.csv.gz` anywhere below a folder, ignoring upper and lower case."""

    def __init__(self, root, chunk=4_000_000):
        self.root, self.chunk = Path(root), chunk
        if not self.root.is_dir():
            raise FileNotFoundError(f"Folder not found: {self.root}")
        self.index = {}
        for p in sorted(self.root.rglob("*")):
            n = p.name.lower()
            for suffix in (".csv.gz", ".csv"):
                if n.endswith(suffix):
                    self.index.setdefault(n[: -len(suffix)], p)

    def has(self, name):
        return name.lower() in self.index

    def path(self, name):
        if not self.has(name):
            raise FileNotFoundError(f"No {name}.csv or {name}.csv.gz below {self.root}")
        return self.index[name.lower()]

    def read(self, name, columns, keep=None, numeric=()):
        """Reads the listed columns (all as text, then `numeric` converted) chunk by chunk.

        `keep` receives each chunk and returns the rows to retain, so large files are filtered as
        they are read and never held in memory in full.
        """
        path = self.path(name)
        header = {c.lower(): c for c in pd.read_csv(path, nrows=0).columns}
        missing = [c for c in columns if c.lower() not in header]
        if missing:
            raise KeyError(f"{path.name} has no column {missing}; found {sorted(header)}")
        frames = []
        for part in pd.read_csv(path, usecols=[header[c.lower()] for c in columns], dtype=str,
                                keep_default_na=False, na_values=[""], chunksize=self.chunk):
            part.columns = [c.lower() for c in part.columns]
            for c in numeric:
                part[c] = pd.to_numeric(part[c], errors="coerce")
            if keep is not None:
                part = keep(part)
            if len(part):
                frames.append(part)
        if not frames:
            return pd.DataFrame(columns=[c.lower() for c in columns])
        return pd.concat(frames, ignore_index=True)
