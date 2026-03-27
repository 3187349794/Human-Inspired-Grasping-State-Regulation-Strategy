"""
Freeze-Dried Data (FDD): A simple on-disk key-value store for ML datasets.
Keys are picklable objects stored in an in-memory index.
Values are picklable objects stored on disk.
Once finalized (closed), the file is immutable.
"""

import pickle as pkl
import errno
import os
import zlib
import bz2
import gzip
from typing import Any, Dict, Iterator, Tuple


class FDD:
    CUSTOM_ATTRIBUTE_TAG = 'FDD_CUSTOM_ATTRIBUTES'

    def __init__(self, filename: str, write_or_overwrite: bool = False,
                 read_only: bool = False, compression: str = 'none') -> None:
        self.__dict__['_initializing'] = True

        self.is_open = False
        self.filename = filename
        self.write_or_overwrite = write_or_overwrite
        self.read_only = read_only
        self.compression = compression
        self.custom_properties = {}

        self._init_compression(compression)

        if hasattr(os, 'register_at_fork'):
            os.register_at_fork(after_in_child=self._after_fork)

        self._open_file()
        self._initializing = False

    def _open_file(self) -> None:
        if self.write_or_overwrite and os.path.exists(self.filename):
            os.remove(self.filename)
        if self.read_only and not os.path.exists(self.filename):
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), self.filename)

        self.mode = 'create_mode' if not os.path.exists(self.filename) else 'read_mode'
        self.file = open(self.filename, 'wb+' if self.mode == 'create_mode' else 'rb+')
        self.is_open = True
        self.index = self._get_existing_index() if self.mode == 'read_mode' else {}
        if self.mode == 'create_mode':
            self.current_offset = 0

    def _init_compression(self, compression):
        compressors = {
            'zlib': (zlib.compress, zlib.decompress),
            'bz2': (bz2.compress, bz2.decompress),
            'gzip': (gzip.compress, gzip.decompress),
            'none': (lambda x: x, lambda x: x)
        }
        if isinstance(compression, tuple) and len(compression) == 2:
            if callable(compression[0]) and callable(compression[1]):
                compressors['custom'] = compression
                compression = 'custom'
        if compression not in compressors:
            raise ValueError(f"Unsupported compression: {compression}")
        self.compressor = compressors[compression][0]
        self.decompressor = compressors[compression][1]

    def _get_existing_index(self) -> Dict[Any, Tuple[int, int]]:
        self.file.seek(-8, 2)
        index_size = int.from_bytes(self.file.read(8), 'little')
        self.file.seek(-(8 + index_size), 2)
        index_data = self.file.read(index_size)
        index = pkl.loads(self.decompressor(index_data))
        if self.CUSTOM_ATTRIBUTE_TAG in index:
            self.custom_properties = index[self.CUSTOM_ATTRIBUTE_TAG]
            del index[self.CUSTOM_ATTRIBUTE_TAG]
        return index

    def close(self) -> None:
        if self.mode == 'create_mode':
            if self.custom_properties:
                self.index[self.CUSTOM_ATTRIBUTE_TAG] = self.custom_properties
            index_data = self.compressor(pkl.dumps(self.index))
            self.file.write(index_data)
            self.file.write(len(index_data).to_bytes(8, 'little'))
        self.file.close()
        self.is_open = False

    def __setitem__(self, key: Any, item: Any) -> None:
        if key in self.index:
            raise ValueError(f"Key {key} already exists. FDD does not support reassignment.")
        if self.mode == 'read_mode':
            raise ValueError("Cannot insert into a read-mode FDD.")
        data = self.compressor(pkl.dumps(item))
        self._write_raw(key, data)

    def __getitem__(self, key: Any) -> Any:
        start, data_len = self.index[key]
        self.file.seek(start)
        data = self.file.read(data_len)
        return pkl.loads(self.decompressor(data))

    def _write_raw(self, key: Any, data: bytes) -> None:
        data_len = len(data)
        self.file.write(data)
        self.index[key] = (self.current_offset, data_len)
        self.current_offset += data_len

    def _after_fork(self) -> None:
        self.file.close()
        self.file = open(self.filename, 'rb+')

    # --- Attribute handling for custom properties ---
    def __getattr__(self, name: str) -> Any:
        if name in self.custom_properties:
            return self.custom_properties[name]
        raise AttributeError(f"'{type(self).__name__}' has no attribute '{name}'")

    def __setattr__(self, name: str, value: Any) -> None:
        if self._initializing:
            super().__setattr__(name, value)
        elif name in self.__dict__ or name in type(self).__dict__:
            super().__setattr__(name, value)
        else:
            if self.mode != 'create_mode':
                raise ValueError("Cannot set custom properties in read mode.")
            self.custom_properties[name] = value

    def __delattr__(self, name: str) -> None:
        if name in self.custom_properties:
            del self.custom_properties[name]
        else:
            super().__delattr__(name)

    # --- Container interface ---
    def keys(self) -> Iterator[Any]:
        return self.index.keys()

    def __contains__(self, item: Any) -> bool:
        return item in self.index

    def __len__(self) -> int:
        return len(self.index)

    def items(self) -> Iterator[Tuple[Any, Any]]:
        class _Items:
            def __init__(self, parent):
                self.parent = parent
            def __iter__(self):
                for k in self.parent.keys():
                    yield k, self.parent[k]
            def __len__(self):
                return len(self.parent.index)
        return _Items(self)

    def update(self, dct: Dict[Any, Any]) -> None:
        for k, v in dct.items():
            self[k] = v

    def __enter__(self) -> 'FDD':
        return self

    def __exit__(self, *args) -> None:
        if self.is_open:
            self.close()

    def __del__(self) -> None:
        if self.is_open:
            self.close()
