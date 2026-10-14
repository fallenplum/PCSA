"""Hash the committed N42 source, lock, report and compact result artifacts."""
import json
import n42_common as c


def main():
    lock=c.json.loads(c.LOCK.read_text())
    for name,digest in lock['source_code_sha256'].items():
        assert c.sha(c.ROOT/name)==digest,('LOCKED_SOURCE_CHANGED',name)
    files=['configs/N42_CRDF_LOCK.json','.gitattributes','.gitignore',
        'scripts/n42_common.py','scripts/run_n42.py','scripts/prepare_n42.py',
        'scripts/check_n42_architecture.py','scripts/finalize_n42.py','scripts/reproduce_n42.py',
        'scripts/capture_n42_sources.py','scripts/audit_n42_delivery.py','src/models/n42_crdf.py',
        'report/n42/N42_CRDF_REPORT.md','report/n42/REPRODUCE.md','report/n42/PRIMARY_SOURCES.json',
        'results/n42/ARCHITECTURE_CHECK.json','results/n42/MINIMAL_METADATA_CHECK.json',
        'results/n42/SCREEN_DOMAIN_RESULTS.csv','results/n42/SCREEN_BATTERY_RESULTS.csv',
        'results/n42/SCREEN_SUMMARY.csv','results/n42/SCREEN_MATRIX.csv',
        'results/n42/SCREEN_GATE.json','results/n42/SCREEN_VERIFICATION.json',
        'results/n42/REFERENCE_SUMMARY.csv','results/n42/DONE.json']
    paths={p:c.sha(c.ROOT/p) for p in files}
    result={'experiment':'N42 CRDF','branch':'codex/n42-condition-residualized-degradation',
        'parent_commit':lock['parent_commit'],'protocol_lock_sha256':c.sha(c.LOCK),
        'feature_input_sha256':lock['features']['sha256'],'source_code_lock_verified':True,
        'committed_artifact_sha256':paths,'checkpoint_storage':'local ignored .cache; content hashes in manifests',
        'large_raw_data_and_papers_committed':False}
    c.jwrite(c.OUT/'DELIVERY_MANIFEST.json',result)
    result['delivery_manifest_sha256']=c.sha(c.OUT/'DELIVERY_MANIFEST.json')
    print(c.json.dumps(result))


if __name__=='__main__':main()
