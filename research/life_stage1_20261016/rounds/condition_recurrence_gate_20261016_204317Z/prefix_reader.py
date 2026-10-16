"""Prefix-stopping reader for dictionary/list BatteryLife pickles.

The pure-Python pickle VM stops before decoding retained record limit+1.
Only supplied cycle summaries survive in memory. No full-file fallback exists.
"""
import hashlib
import pickle


class PrefixComplete(Exception):
    pass

class FingerprintedStream:
    def __init__(self, source):
        self.source = source
        self.digest = hashlib.sha256()
        self.bytes_read = 0
    def _remember(self, value):
        self.digest.update(value)
        self.bytes_read += len(value)
        return value
    def read(self, n=-1):
        return self._remember(self.source.read(n))
    def readline(self):
        return self._remember(self.source.readline())

class PrefixUnpickler(pickle._Unpickler):
    dispatch = pickle._Unpickler.dispatch.copy()
    def __init__(self, stream, limit, summarizer):
        super().__init__(stream)
        self.summarizer = summarizer
        self.limit = limit
        self.cycle_list = None
        self.pending = None
        self.rows = []
        self.header = {}
        self.global_names = set()
    def find_class(self, module, name):
        self.global_names.add((module, name))
        allowed = {
            ("numpy", "ndarray"), ("numpy", "dtype"),
            ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
            ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
            ("numpy.core.numeric", "_frombuffer"), ("numpy._core.numeric", "_frombuffer"),
            ("_codecs", "encode"), ("builtins", "bytes"), ("builtins", "bytearray"),
        }
        if (module, name) not in allowed:
            raise ValueError("UNSUPPORTED_PICKLE_GLOBAL")
        return super().find_class(module, name)
    def _direct_cycle_position(self):
        if self.cycle_list is None:
            return False
        return bool((self.metastack and self.metastack[-1] and self.metastack[-1][-1] is self.cycle_list)
                    or (self.stack and self.stack[-1] is self.cycle_list))
    def _finish_pending(self):
        if self.pending is not None:
            row = self.summarizer(self.pending, len(self.rows)+1)
            self.rows.append(row)
            # Release channels once summarized; this changes only in-memory objects.
            self.pending.clear()
            self.pending["__retained_summary__"] = row
            self.pending = None
        if len(self.rows) >= self.limit:
            raise PrefixComplete
    def load_empty_dictionary(self):
        direct = self._direct_cycle_position()
        if direct:
            self._finish_pending()
        super().load_empty_dictionary()
        if direct:
            self.pending = self.stack[-1]
    def load_empty_list(self):
        if self.stack and isinstance(self.stack[-1], str) and self.stack[-1] == "cycle_data":
            if self.cycle_list is not None:
                raise ValueError("MULTIPLE_CYCLE_DATA_LISTS")
            prior = self.stack[:-1]
            if len(prior) % 2:
                raise ValueError("UNSUPPORTED_TOP_LEVEL_PICKLE_LAYOUT")
            self.header = {prior[i]: prior[i+1] for i in range(0, len(prior), 2)}
            super().load_empty_list()
            self.cycle_list = self.stack[-1]
            return
        if self._direct_cycle_position():
            raise ValueError("NON_DICTIONARY_RETAINED_RECORD")
        super().load_empty_list()
    def load_setitems(self):
        super().load_setitems()
        if self.pending is not None and self.stack[-1] is self.pending:
            if len(self.pending) >= 1000:
                raise ValueError("UNSUPPORTED_MULTIBATCH_CYCLE_DICTIONARY")
            self._finish_pending()
    def load_setitem(self):
        super().load_setitem()
        if self.pending is not None and self.stack[-1] is self.pending:
            self._finish_pending()
    def load_appends(self):
        target = self.metastack[-1][-1] if self.metastack and self.metastack[-1] else None
        if target is self.cycle_list:
            self._finish_pending()
            if any(not isinstance(x, dict) or "__retained_summary__" not in x for x in self.stack):
                raise ValueError("UNSUPPORTED_CYCLE_LIST_LAYOUT")
        super().load_appends()
    def load_append(self):
        target = self.stack[-2] if len(self.stack) >= 2 else None
        if target is self.cycle_list:
            self._finish_pending()
            if not isinstance(self.stack[-1], dict) or "__retained_summary__" not in self.stack[-1]:
                raise ValueError("UNSUPPORTED_CYCLE_LIST_LAYOUT")
        super().load_append()
    def _get(self, method):
        direct = self._direct_cycle_position()
        if direct:
            self._finish_pending()
        method()
        if direct:
            value = self.stack[-1]
            if not isinstance(value, dict):
                raise ValueError("NON_DICTIONARY_RETAINED_RECORD")
            if "__retained_summary__" in value:
                row = dict(value["__retained_summary__"])
                row["retained_ordinal"] = len(self.rows)+1
                self.rows.append(row)
                if len(self.rows) >= self.limit:
                    raise PrefixComplete
            else:
                self.pending = value
    def load_binget(self):
        self._get(super().load_binget)
    def load_long_binget(self):
        self._get(super().load_long_binget)
    def load_get(self):
        self._get(super().load_get)

for _opcode, _method in (
    (pickle.EMPTY_DICT, PrefixUnpickler.load_empty_dictionary),
    (pickle.EMPTY_LIST, PrefixUnpickler.load_empty_list),
    (pickle.SETITEMS, PrefixUnpickler.load_setitems),
    (pickle.SETITEM, PrefixUnpickler.load_setitem),
    (pickle.APPENDS, PrefixUnpickler.load_appends),
    (pickle.APPEND, PrefixUnpickler.load_append),
    (pickle.BINGET, PrefixUnpickler.load_binget),
    (pickle.LONG_BINGET, PrefixUnpickler.load_long_binget),
    (pickle.GET, PrefixUnpickler.load_get),
):
    PrefixUnpickler.dispatch[_opcode[0]] = _method

def read_prefix(source, summarizer, limit=200):
    stream = FingerprintedStream(source)
    reader = PrefixUnpickler(stream, limit, summarizer)
    stopped = False
    try:
        root = reader.load()
        if reader.cycle_list is None:
            raise ValueError("NO_SUPPORTED_CYCLE_DATA_LIST")
        if isinstance(root, dict):
            reader.header.update({k: v for k, v in root.items() if k != "cycle_data"})
        reader._finish_pending()
    except PrefixComplete:
        stopped = True
    return {"rows": reader.rows, "header": reader.header,
            "stopped_at_requested_prefix": stopped, "decoded_retained_records": len(reader.rows),
            "serialized_bytes_read": stream.bytes_read, "read_bytes_sha256": stream.digest.hexdigest(),
            "fingerprint_scope": "serialized bytes actually read, including pickle frame prefetch; not an unread complete-file digest",
            "pickle_globals": sorted(reader.global_names)}
