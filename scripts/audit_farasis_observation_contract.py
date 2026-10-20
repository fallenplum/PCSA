"""Farasis metadata/schema audit. No numerical observation reader exists here.

The official mapping also contains future-life labels. A streaming XLSX reader
converts only the explicitly allowed cell/group/type columns. XML/ZIP bytes can
pass through I/O, but other cell values are not collected, converted or used.
Real audit execution requires the separate --run-schema-audit command; importing
this module never reads a dataset. No torch, numpy, model, fitting or downloads.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import posixpath
import re
import xml.etree.ElementTree as ET
import xml.sax
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from xml.sax.handler import ContentHandler, feature_external_ges, feature_external_pes
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT.parent.parent / "BatteryLife/dataset/DATA"
DEFAULT_V1 = ROOT.parent.parent / "BatteryLife/dataset/external/farasis_discovery_v1"
PRIVATE = ROOT / ".cache/autonomous_research_20261020/farasis_contract"
PUBLIC = ROOT / "report/autonomous_research_20261020/farasis_contract"
EXPECTED_CELLS = 123
EXPECTED_GROUPS = 37
EXPECTED_TYPES = 8
SOURCE_GROUPS = 30
PARTITION_SEED = "PCSA_FARASIS_OBSERVATION_AUDIT_V1_20261020"
ALLOWED_HEADERS = {"cell index": "cell", "group index": "group", "cell type": "cell_type"}
NUMERICAL_AUDIT_ENABLED = False
NOMINAL_AH_REFERENCE = {"PA-b1": 73., "PA-b2": 73., "PA-b3": 73.,
                        "PB-b1": 76., "PB-b2": 76., "PC-b1": 76., "PC-b2": 76., "PD": 84.}
STATIC_EVIDENCE = PUBLIC / "STATIC_PROTOCOL_EVIDENCE.md"
STATIC_EVIDENCE_SHA256 = "96a517dcfbce7f0d15bb61f86daacf33190391c9e90713d1d1d4fcb093e45645"
EXPECTED_SMALL_FILES = {
    "mapping": ("number_relationship.xlsx", "3274c77e71ef5dd42436e9d09ac08108154b3b87ace6059b7ff985f320cb3086"),
    "v1_readme": ("readme.txt", "b515699ac44e3b5bc81b9b60a6b78ed4b2afc8811f5a1dc4f2a7362097867ef7"),
    "v1_rpt_zip": ("rpt_data.zip", "fe688b126846715f493a8141b19c233487754bbcc3836270e566076be1842f3f"),
    "local_revision_readme": ("readme.txt", "85f7d6d896307d7f1118888be88c103f734b728b14645ca9e9632dad8ea3eb03"),
    "local_revision_rpt_zip": ("rpt_data.zip", "6999fb8dbb08d16fa1503fce0fad7381bf17b9a0d04d08ece7ff1820e7e670a5"),
}
MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PACKAGE_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
RPT_IDENTIFIER_HEADERS = ("rpt number", "rpt")
CAPACITY_CANDIDATE_HEADERS = ("discharge_cap", "discharge_ah")


class ContractBlocked(RuntimeError):
    """The exact metadata contract is missing/ambiguous. Never guess a repair."""


class NumericalReadForbidden(ContractBlocked):
    pass


class _StopHeader(Exception):
    pass


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(part)
    return value.hexdigest()


def jwrite(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


def normalize_header(value):
    return re.sub(r"\s+", " ", str(value).strip()).casefold()


def _parser(handler):
    parser = xml.sax.make_parser()
    # Dataset XML is data: no external entities, network or filesystem references.
    for feature in (feature_external_ges, feature_external_pes):
        try:
            parser.setFeature(feature, False)
        except xml.sax.SAXNotSupportedException:
            pass
    parser.setContentHandler(handler)
    return parser


def _safe_member(name):
    normalized = posixpath.normpath(name.replace("\\", "/"))
    if normalized.startswith("../") or normalized.startswith("/") or ":" in normalized:
        raise ContractBlocked("UNSAFE_XLSX_OR_ARCHIVE_MEMBER")
    return normalized


def workbook_first_sheet(archive):
    root = ET.fromstring(archive.read("xl/workbook.xml"))
    sheets = root.find(f"{{{MAIN_NS}}}sheets")
    if sheets is None or not len(sheets):
        raise ContractBlocked("MAPPING_WORKBOOK_HAS_NO_SHEET")
    first = sheets[0]
    relationship = first.attrib.get(f"{{{REL_NS}}}id")
    relationships = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
    found = [entry for entry in relationships if entry.attrib.get("Id") == relationship]
    if len(found) != 1 or found[0].attrib.get("TargetMode") == "External":
        raise ContractBlocked("AMBIGUOUS_OR_EXTERNAL_MAPPING_SHEET")
    target = found[0].attrib["Target"]
    if target.startswith("/xl/"):
        member = _safe_member(target[1:])
    else:
        member = _safe_member(posixpath.join("xl", target))
    if not member.startswith("xl/worksheets/") or member not in archive.namelist():
        raise ContractBlocked("MAPPING_SHEET_PATH_NOT_LOCAL_WORKSHEET")
    return member, first.attrib.get("name", "")


class _SheetCells(ContentHandler):
    """Collect only first-row headers or cells in selected columns.

    For ignored columns, characters() never appends/normalizes their value.
    Whole XML bytes still transit the SAX parser; this is a computation boundary.
    """
    def __init__(self, *, header_only=False, columns=None, callback=None):
        super().__init__()
        self.header_only = header_only
        self.columns = columns
        self.callback = callback
        self.row = None
        self.row_cells = {}
        self.column = None
        self.cell_type = None
        self.allowed = False
        self.capture = False
        self.formula = False
        self.buffer = []
        self.headers = {}

    def startElement(self, name, attrs):
        name = name.split(":")[-1]
        if name == "row":
            self.row = int(attrs.get("r", "0"))
            self.row_cells = {}
        elif name == "c":
            address = attrs.get("r", "")
            matched = re.fullmatch(r"([A-Z]+)([1-9][0-9]*)", address)
            if matched is None:
                raise ContractBlocked("XLSX_CELL_REQUIRES_EXPLICIT_ADDRESS")
            self.column = matched.group(1)
            self.allowed = self.row == 1 if self.header_only else self.column in self.columns and self.row > 1
            self.cell_type = attrs.get("t", "n")
            self.capture = False
            self.formula = False
            self.buffer = []
        elif self.allowed and name == "f":
            self.formula = True
        elif self.allowed and name in ("v", "t"):
            self.capture = True

    def characters(self, content):
        if self.allowed and self.capture:
            self.buffer.append(content)

    def endElement(self, name):
        name = name.split(":")[-1]
        if name in ("v", "t"):
            self.capture = False
        elif name == "c":
            if self.allowed:
                if self.formula:
                    raise ContractBlocked("FORMULA_IN_ALLOWED_METADATA_COLUMN")
                self.row_cells[self.column] = (self.cell_type, "".join(self.buffer))
            self.allowed = False
            self.buffer = []
        elif name == "row":
            if self.header_only and self.row == 1:
                self.headers = dict(self.row_cells)
                raise _StopHeader()
            if not self.header_only and self.row > 1 and self.callback is not None:
                self.callback(self.row, self.row_cells)


class _SelectedStrings(ContentHandler):
    def __init__(self, requested):
        super().__init__()
        self.requested = set(requested)
        self.index = -1
        self.in_text = False
        self.buffer = []
        self.values = {}

    def startElement(self, name, attrs):
        name = name.split(":")[-1]
        if name == "si":
            self.index += 1
            self.buffer = []
        elif name == "t":
            self.in_text = self.index in self.requested

    def characters(self, content):
        if self.in_text:
            self.buffer.append(content)

    def endElement(self, name):
        name = name.split(":")[-1]
        if name == "t":
            self.in_text = False
        elif name == "si" and self.index in self.requested:
            self.values[self.index] = "".join(self.buffer)


def _shared_strings(archive, requested):
    if not requested:
        return {}
    if "xl/sharedStrings.xml" not in archive.namelist():
        raise ContractBlocked("SHARED_STRING_TABLE_REQUIRED")
    handler = _SelectedStrings(requested)
    with archive.open("xl/sharedStrings.xml") as stream:
        _parser(handler).parse(stream)
    if set(handler.values) != set(requested):
        raise ContractBlocked("MISSING_SELECTED_SHARED_STRING")
    return handler.values


def _decode_cell(cell, strings):
    kind, text = cell
    if kind == "s":
        return strings[int(text)]
    if kind in ("n", "inlineStr", "str"):
        return text
    raise ContractBlocked("UNSUPPORTED_ALLOWED_METADATA_CELL_TYPE")


def _header(archive, member):
    handler = _SheetCells(header_only=True)
    try:
        with archive.open(member) as stream:
            _parser(handler).parse(stream)
    except _StopHeader:
        pass
    if not handler.headers:
        raise ContractBlocked("MAPPING_HEADER_MUST_BE_FIRST_ROW")
    requested = {int(text) for kind, text in handler.headers.values() if kind == "s"}
    strings = _shared_strings(archive, requested)
    return {column: str(_decode_cell(value, strings)) for column, value in handler.headers.items()}


def xlsx_schema(path):
    """Headers only; no cell capacity, resistance, time or lifetime rows."""
    with ZipFile(path) as archive:
        member, sheet_name = workbook_first_sheet(archive)
        return dict(first_sheet_name=sheet_name, headers=list(_header(archive, member).values()))


def rpt_header_contract(schema):
    """Register only observed names, without converting or equating their data."""
    headers = schema["headers"]
    normalized = [normalize_header(name) for name in headers]
    identifier = [name for name in headers if normalize_header(name) in RPT_IDENTIFIER_HEADERS]
    capacity = [name for name in headers if normalize_header(name) in CAPACITY_CANDIDATE_HEADERS]
    if len(identifier) > 1:
        raise ContractBlocked("AMBIGUOUS_RPT_IDENTIFIER_COLUMNS_NO_AUTOMATIC_CHOICE")
    if len(capacity) > 1:
        raise ContractBlocked("AMBIGUOUS_CAPACITY_CANDIDATE_COLUMNS_NO_AUTOMATIC_CHOICE")
    if len(identifier) != 1 or len(capacity) != 1 or normalized.count("time_stamp") != 1:
        raise ContractBlocked("RPT_CAPACITY_SCHEMA_NOT_CONFIRMED")
    return dict(identifier_header_original=identifier[0], capacity_header_original=capacity[0],
                timestamp_header_original=headers[normalized.index("time_stamp")],
                capacity_field_numeric_or_unit_equivalence_asserted=False,
                extra_fields_interpreted_as_future_visible_or_masks=False)


def _positive_integer(value, field):
    try:
        numeric = Decimal(str(value).strip())
    except InvalidOperation as error:
        raise ContractBlocked(f"INVALID_{field.upper()}_METADATA") from error
    # A group index is a categorical key and may legitimately be zero-based.
    minimum = 0 if field == "group" else 1
    if not numeric.is_finite() or numeric < minimum or numeric != numeric.to_integral_value():
        raise ContractBlocked(f"INVALID_{field.upper()}_METADATA")
    return str(int(numeric))


def read_allowed_mapping(path, *, expected_sha256=EXPECTED_SMALL_FILES["mapping"][1]):
    if expected_sha256 is not None and sha(path) != expected_sha256:
        raise ContractBlocked("MAPPING_VERSION_IDENTITY_UNCONFIRMED")
    with ZipFile(path) as archive:
        member, sheet_name = workbook_first_sheet(archive)
        headers = _header(archive, member)
        selected = {}
        for column, name in headers.items():
            normalized = normalize_header(name)
            if normalized in ALLOWED_HEADERS:
                if ALLOWED_HEADERS[normalized] in selected.values():
                    raise ContractBlocked("DUPLICATE_ALLOWED_MAPPING_HEADER")
                selected[column] = ALLOWED_HEADERS[normalized]
        if set(selected.values()) != {"cell", "group", "cell_type"}:
            raise ContractBlocked("EXACT_CELL_GROUP_TYPE_HEADERS_REQUIRED")
        captured = []
        def collect(row_number, row):
            if not row or all(not value[1].strip() for value in row.values()):
                return
            if set(row) != set(selected):
                raise ContractBlocked("INCOMPLETE_ALLOWED_MAPPING_ROW")
            captured.append((row_number, dict(row)))
        handler = _SheetCells(columns=set(selected), callback=collect)
        with archive.open(member) as stream:
            _parser(handler).parse(stream)
        requested = {int(text) for _, row in captured for kind, text in row.values() if kind == "s"}
        strings = _shared_strings(archive, requested)
        result = []
        for row_number, row in captured:
            decoded = {selected[column]: _decode_cell(cell, strings) for column, cell in row.items()}
            result.append(dict(cell=_positive_integer(decoded["cell"], "cell"),
                               group=_positive_integer(decoded["group"], "group"),
                               cell_type=str(decoded["cell_type"]).strip(), mapping_row=row_number))
        return result, dict(first_sheet_name=sheet_name, selected_columns=list(selected),
                            allowed_fields=["cell", "group", "cell_type"], life_values_decoded=0,
                            ignored_columns=[column for column in headers if column not in selected])


def validate_mapping(records, *, cells=EXPECTED_CELLS, groups=EXPECTED_GROUPS, types=EXPECTED_TYPES):
    if len(records) != cells or len({row["cell"] for row in records}) != cells:
        raise ContractBlocked("CELL_COUNT_OR_DUPLICATE_MAPPING_CONFLICT")
    if len({row["group"] for row in records}) != groups:
        raise ContractBlocked("GROUP_COUNT_NOT_CONFIRMED")
    if any(not row["cell_type"] for row in records):
        raise ContractBlocked("MISSING_RECORDED_CELL_TYPE")
    observed_types = {row["cell_type"] for row in records}
    multi_type_groups = [group for group in {row["group"] for row in records}
                         if len({row["cell_type"].casefold() for row in records if row["group"] == group}) > 1]
    questions = []
    if len(observed_types) != types:
        questions.append("RECORDED_CELL_TYPE_VOCABULARY_DIFFERS_FROM_REPORTED_EIGHT_TYPES")
    if multi_type_groups:
        questions.append("CLARIFY_GROUP_SAME_TYPE_VERSUS_RECORDED_TYPE_OR_BATCH_LABEL_SEMANTICS")
    return dict(observed_cell_type_count=len(observed_types), reported_reference_type_count=types,
                groups_with_multiple_recorded_types=len(multi_type_groups),
                metadata_questions=questions,
                interpretation="Readme says same type within group; exact Cell Type versus batch-label equivalence is not assumed")


def partition_groups(records, *, seed=PARTITION_SEED, source_count=SOURCE_GROUPS):
    groups = sorted({row["group"] for row in records})
    if not 0 < source_count < len(groups):
        raise ContractBlocked("NONEMPTY_SOURCE_AND_SEALED_GROUPS_REQUIRED")
    ordered = sorted(groups, key=lambda group: (hashlib.sha256((seed + "|group=" + group).encode()).hexdigest(), group))
    source = set(ordered[:source_count])
    return [dict(row, audit_role="source" if row["group"] in source else "sealed") for row in records]


def require_numeric_access(*args, **kwargs):
    """No CLI flag, private role, or caller can enable numerical reads in v1."""
    raise NumericalReadForbidden("SCHEMA_PHASE_ONLY_NUMERICAL_AUDIT_NOT_AUTHORIZED")


def parquet_schema(path):
    """Read footer schema; do not inspect row-group statistics or decode columns."""
    import pyarrow.parquet as pq
    schema = pq.ParquetFile(path).schema_arrow
    return [{"name": field.name, "type": str(field.type)} for field in schema]


def _cell_from_filename(path):
    matched = re.match(r"^([0-9]+)_", Path(path).name)
    if matched is None:
        raise ContractBlocked("EXACT_CELL_FILENAME_PREFIX_REQUIRED")
    return _positive_integer(matched.group(1), "cell")


def _is_documented_missing_aging_class(path):
    # Metadata evidence only: never infer availability from the numerical row count.
    return any(re.search(r"(?:^|[_ -])(MP|Driving)(?:$|[_ -])", part, re.IGNORECASE)
               for part in Path(path).parts)


def inventory_files(data_root, records):
    root = Path(data_root).resolve()
    metadata = {row["cell"]: row for row in records}
    result = {cell: {"mapping": row, "parquet": [], "rpt": [], "updated": []} for cell, row in metadata.items()}
    for kind, directory, suffix in (("parquet", "parquet_data", ".parquet"),
                                     ("rpt", "rpt_data", ".xlsx"),
                                     ("updated", "updated_data", ".parquet")):
        parent = root / directory
        if not parent.is_dir():
            raise ContractBlocked(f"MISSING_{kind.upper()}_DIRECTORY")
        for path in sorted(parent.rglob("*" + suffix)):
            resolved = path.resolve()
            if not resolved.is_relative_to(root):
                raise ContractBlocked("DATA_FILE_SYMLINK_ESCAPE")
            cell = _cell_from_filename(path)
            if cell not in metadata:
                raise ContractBlocked("FILE_CELL_NOT_IN_EXACT_MAPPING")
            # IDs are globally unique in the verified mapping. A directory label
            # can encode a batch finer than Cell Type; report its literal match
            # rather than declaring a legitimate cross-batch group corrupt.
            type_match = metadata[cell]["cell_type"].casefold() in {part.casefold() for part in path.relative_to(parent).parts[:-1]}
            result[cell][kind].append(dict(path=path.relative_to(root).as_posix(), bytes=path.stat().st_size,
                                           sha256=sha(path),
                                           mapping_type_exact_directory_match=type_match if kind != "updated" else None,
                                           documented_missing_aging_class=_is_documented_missing_aging_class(path.relative_to(root))))
    for cell, row in result.items():
        if len(row["parquet"]) != 1 or len(row["rpt"]) != 1 or len(row["updated"]) > 1:
            raise ContractBlocked("MISSING_OR_AMBIGUOUS_CELL_FILES_NO_FUZZY_MATCH")
    return result


def small_file_identities(data_root, v1_root):
    data_root, v1_root = Path(data_root), Path(v1_root)
    result = {}
    for key, (filename, expected) in EXPECTED_SMALL_FILES.items():
        parent = v1_root if key.startswith("v1_") else data_root
        path = parent / filename
        if not path.is_file() or sha(path) != expected:
            raise ContractBlocked(f"UNRECOGNIZED_REGISTERED_METADATA_VERSION:{key}")
        result[key] = dict(sha256=expected, bytes=path.stat().st_size)
    # Both the local revision and official v1 must agree on the identity/group mapping.
    if sha(v1_root / "number_relationship.xlsx") != EXPECTED_SMALL_FILES["mapping"][1]:
        raise ContractBlocked("OFFICIAL_AND_LOCAL_MAPPING_DIFFER")
    return result


def run_schema_audit(data_root, v1_root, *, private_output=PRIVATE, public_output=PUBLIC):
    """Metadata access only for both roles. Numerical audit remains blocked."""
    data_root, v1_root = Path(data_root).resolve(), Path(v1_root).resolve()
    private_output, public_output = Path(private_output), Path(public_output)
    if any(output.resolve().is_relative_to(original)
           for output in (private_output, public_output) for original in (data_root, v1_root)):
        raise ContractBlocked("AUDIT_OUTPUT_MUST_NOT_MODIFY_ORIGINAL_DATA_DIRECTORY")
    if (private_output / "PRIVATE_AUDIT_MANIFEST.json").exists():
        raise ContractBlocked("EXISTING_AUDIT_MANIFEST_IMMUTABLE_NO_OVERWRITE")
    if not STATIC_EVIDENCE.is_file() or sha(STATIC_EVIDENCE) != STATIC_EVIDENCE_SHA256:
        raise ContractBlocked("REGISTERED_STATIC_REFERENCE_DOCUMENT_CHANGED_OR_MISSING")
    private_output.mkdir(parents=True, exist_ok=True)
    public_output.mkdir(parents=True, exist_ok=True)
    # Stop before partition if the exact group table/version is not established.
    identities = small_file_identities(data_root, v1_root)
    records, mapping_schema = read_allowed_mapping(data_root / "number_relationship.xlsx")
    mapping_validation = validate_mapping(records)
    partition = partition_groups(records)
    inventory = inventory_files(data_root, partition)
    for cell, row in inventory.items():
        row["parquet"][0]["schema"] = parquet_schema(data_root / row["parquet"][0]["path"])
        row["rpt"][0]["schema"] = xlsx_schema(data_root / row["rpt"][0]["path"])
        row["rpt"][0]["header_contract"] = rpt_header_contract(row["rpt"][0]["schema"])
        names = {field["name"] for field in row["parquet"][0]["schema"]}
        if not {"time_stamp", "current (A)", "voltage (V)", "rpt", "source", "step_no"}.issubset(names):
            raise ContractBlocked("RAW_OBSERVATION_STATE_SCHEMA_MISSING")
        for updated in row["updated"]:
            updated["schema"] = parquet_schema(data_root / updated["path"])
    missing = sum(row["parquet"][0]["documented_missing_aging_class"] for row in inventory.values())
    pending_checks = ["CHECK_RAW_BUNDLE_VERSION_AND_REVISED_FILE_CORRESPONDENCE",
                      "MATCH_RECORDED_TYPE_TO_PUBLISHED_STATIC_NOMINAL_AH_AND_VERIFY_UNITS",
                      "VERIFY_CAPACITY_VERSUS_DCR_EVENT_TIME_PAIRING_ON_SOURCE",
                      "VERIFY_DISCHARGE_CAP_AND_DISCHARGE_AH_UNITS_AND_TEST_STATE_WITHOUT_ASSUMING_EQUIVALENCE",
                      "CHECK_REFERENCE_TEST_RATE_TEMPERATURE_AND_FULL_DISCHARGE_SUPPORT_ON_SOURCE",
                      "VERIFY_STRICT_CUTOFF_AND_ACTUAL_EFC_SOURCE_COORDINATES"]
    if missing != 7:
        pending_checks.append("CONFIRM_SEVEN_MISSING_AGING_IDENTITIES_WITHOUT_DROPPING_OR_REPARTITIONING")
    limits = ["No complete future operating plan is established; do not claim plan-conditioned or counterfactual prediction",
              "Unknown future operation does not prohibit source numerical availability checks or marginal capacity prediction under the observed distribution",
              "is_outlier, s, temperature, current and median fields are schema only; no cohort selection, label mask or future-visible input is inferred",
              "Metadata access partition does not erase historical development exposure"]
    nominal = dict(source="Nature final SI printed p74 Table S1; PDF physical p75 zero_based74",
                   reference_document="report/autonomous_research_20261020/farasis_contract/STATIC_PROTOCOL_EVIDENCE.md",
                   nominal_Ah_by_published_type=NOMINAL_AH_REFERENCE,
                   capacity_calibration_reference="C/3 constant-current discharge; SI printed p23 Fig S4",
                   source_pdf_sha256="430bba9558f3097492eda63f780c585a5f8a4f3392458813a31ebbf8e7e274c1",
                   evidence_document_sha256=STATIC_EVIDENCE_SHA256,
                   does_not_certify_all_RPT_temperature_or_rate=True)
    private_manifest = dict(status="SCHEMA_COMPLETE_SOURCE_NUMERICAL_AUDIT_NOT_STARTED", version="FARASIS_OBSERVATION_CONTRACT_SCHEMA_V1",
                            source_root_alias="FARASIS_LOCAL_REVISION", official_v1_alias="FARASIS_ZENODO_V1_SMALL",
                            expected_small_identities=identities, mapping_schema=mapping_schema,
                            mapping_validation=mapping_validation, static_nominal_reference=nominal,
                            partition_rule=dict(seed=PARTITION_SEED, source_group_count=SOURCE_GROUPS,
                                                selection="sha256(seed|group=canonical_group_id)_ascending_first30"),
                            cells=inventory, next_source_numeric_checks=pending_checks, scope_limitations=limits,
                            numerical_values_read=0,
                            life_values_decoded=0, original_files_modified=False)
    private_path = private_output / "PRIVATE_AUDIT_MANIFEST.json"
    jwrite(private_path, private_manifest)
    roles = {}
    for role in ("source", "sealed"):
        subset = [row for row in partition if row["audit_role"] == role]
        roles[role] = dict(groups=len({row["group"] for row in subset}), cells=len(subset),
                           cell_type_counts={kind: sum(row["cell_type"] == kind for row in subset)
                                             for kind in sorted({row["cell_type"] for row in partition})})
    public = dict(status="SCHEMA_COMPLETE_SOURCE_NUMERICAL_AUDIT_NOT_STARTED",
                  date=datetime.now(timezone(timedelta(hours=8))).date().isoformat(),
                  scope="METADATA_SCHEMAS_AND_OPAQUE_FILE_HASHES_ONLY_NO_NEW_BATTERY_NUMERICAL_VALUES",
                  mapping_cells=len(partition), mapping_groups=EXPECTED_GROUPS,
                  mapping_types=len({row["cell_type"] for row in partition}),
                  mapping_validation=mapping_validation, static_nominal_reference=nominal,
                  roles=roles, documented_missing_aging_filename_count=missing,
                  parquet_files=sum(len(r["parquet"]) for r in inventory.values()),
                  rpt_workbooks=sum(len(r["rpt"]) for r in inventory.values()),
                  rpt_identifier_header_counts={name: sum(normalize_header(r["rpt"][0]["header_contract"]["identifier_header_original"]) == name
                                                          for r in inventory.values()) for name in RPT_IDENTIFIER_HEADERS},
                  capacity_candidate_header_counts={name: sum(normalize_header(r["rpt"][0]["header_contract"]["capacity_header_original"]) == name
                                                              for r in inventory.values()) for name in CAPACITY_CANDIDATE_HEADERS},
                  updated_candidates=sum(len(r["updated"]) for r in inventory.values()),
                  private_manifest_sha256=sha(private_path), source_script_sha256=sha(Path(__file__)),
                  protocol_sha256=sha(PUBLIC / "AUDIT_PROTOCOL.md"),
                  mapping_sha256=identities["mapping"]["sha256"],
                  next_source_numeric_checks=pending_checks, scope_limitations=limits,
                  numerical_values_read=0, life_values_decoded=0,
                  schema_roles_only=True, numerical_audit_enabled=False, future_models_trained=0,
                  new_model_inputs_materialized=0, new_train_test_split_created=False,
                  audit_access_partition_created=True, historical_development_exposure_erased=False,
                  original_files_modified=False, new_download_bytes=0)
    jwrite(public_output / "SCHEMA_AUDIT.json", public)
    return public


def begin_full_schema_attempt(ledger_path=None):
    """Exactly one reviewed second attempt; no automatic third execution."""
    ledger_path = Path(ledger_path) if ledger_path is not None else PUBLIC / "SCHEMA_ATTEMPTS.json"
    if not ledger_path.is_file():
        raise ContractBlocked("MISSING_SCHEMA_ATTEMPT_LEDGER")
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    if ledger.get("full_audit_attempts_executed") != 1 or any(row.get("attempt") == 2 for row in ledger["attempts"]):
        raise ContractBlocked("AUDIT_ATTEMPT_ALREADY_STARTED_NO_AUTOMATIC_RETRY")
    if ledger.get("next_full_attempt") != 2 or ledger.get("next_full_attempt_status") != "REGISTERED_NOT_STARTED":
        raise ContractBlocked("SECOND_SCHEMA_ATTEMPT_NOT_REGISTERED")
    expected = ledger.get("next_full_attempt_identity", {})
    if expected.get("source_script_sha256") != sha(Path(__file__)) or expected.get("protocol_sha256") != sha(PUBLIC / "AUDIT_PROTOCOL.md"):
        raise ContractBlocked("REVIEWED_SECOND_ATTEMPT_SOURCE_OR_PROTOCOL_CHANGED")
    ledger["attempts"].append(dict(attempt=2, status="RUNNING", started_Asia_Shanghai=datetime.now(timezone(timedelta(hours=8))).isoformat(),
                                   source_script_sha256=expected["source_script_sha256"], protocol_sha256=expected["protocol_sha256"],
                                   observational_values_read=0, life_values_decoded=0, schema_attempt_optimizer_updates=0,
                                   access_partition_rule_changed=False))
    ledger["full_audit_attempts_executed"] = 2
    ledger["next_full_attempt_status"] = "STARTED_NO_AUTOMATIC_RETRY"
    jwrite(ledger_path, ledger)
    return ledger_path


def finish_full_schema_attempt(ledger_path, report, result_path):
    ledger = json.loads(Path(ledger_path).read_text(encoding="utf-8"))
    found = [row for row in ledger["attempts"] if row.get("attempt") == 2]
    if len(found) != 1 or found[0]["status"] != "RUNNING":
        raise ContractBlocked("SECOND_ATTEMPT_LEDGER_STATE_CHANGED")
    found[0].update(status=report["status"], result_json_sha256=sha(result_path),
                    completed_Asia_Shanghai=datetime.now(timezone(timedelta(hours=8))).isoformat(),
                    observational_values_read=0, life_values_decoded=0, schema_attempt_optimizer_updates=0)
    if "reason" in report:
        found[0]["reason"] = report["reason"]
    ledger["next_full_attempt_status"] = "FINISHED_NO_AUTOMATIC_FOLLOWUP"
    jwrite(ledger_path, ledger)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-schema-audit", action="store_true", required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--v1-root", type=Path, default=DEFAULT_V1)
    args = parser.parse_args()
    try:
        ledger_path = begin_full_schema_attempt()
    except ContractBlocked as error:
        print(json.dumps(dict(status="AUDIT_EXECUTION_REFUSED", reason=str(error))))
        raise SystemExit(2)
    try:
        report = run_schema_audit(args.data_root, args.v1_root)
    except ContractBlocked as error:
        # Error messages are controlled codes; no real IDs, labels or paths are emitted.
        report = dict(status="BLOCKED_METADATA_CONTRACT", reason=str(error), numerical_values_read=0,
                      life_values_decoded=0, numerical_audit_enabled=False, original_files_modified=False)
        jwrite(PUBLIC / "SCHEMA_AUDIT.json", report)
        finish_full_schema_attempt(ledger_path, report, PUBLIC / "SCHEMA_AUDIT.json")
        print(json.dumps(report, indent=2))
        raise SystemExit(2)
    except BaseException as error:
        report = dict(status="FAILED_SCHEMA_EXECUTION", reason=type(error).__name__, numerical_values_read=0,
                      life_values_decoded=0, numerical_audit_enabled=False, original_files_modified=False)
        jwrite(PUBLIC / "SCHEMA_AUDIT.json", report)
        finish_full_schema_attempt(ledger_path, report, PUBLIC / "SCHEMA_AUDIT.json")
        print(json.dumps(report, indent=2))
        raise SystemExit(2)
    finish_full_schema_attempt(ledger_path, report, PUBLIC / "SCHEMA_AUDIT.json")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
