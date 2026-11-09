"""Bind the independent static codec review to its final tested source."""
from pathlib import Path
import ast
import hashlib
import json
import os
import resource
import time

BASE = Path(__file__).resolve().parents[1]
PRODUCT = BASE/'product'
CODE_SHA = '662941fd8836c24d36d3ff345772d8a44cb5fe8e00078867b8720c93314bf3c7'
TEST_SHA = 'dffbd33cfcd676efb0f03e5d4e5a930b1c32c40bb4438e7cad8bbd52815168d6'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    began = time.monotonic()
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    resource.setrlimit(resource.RLIMIT_AS, (256 << 20, 256 << 20))
    resource.setrlimit(resource.RLIMIT_CPU, (30,30))
    module = PRODUCT/'trajectory_codec/shared_temporal.py'
    tests = PRODUCT/'tests/test_shared_temporal.py'
    assert sha(module) == CODE_SHA and sha(tests) == TEST_SHA
    source = module.read_text()
    ast.parse(source)
    unit_path = BASE/'validation/shared-codec-tests.json'
    unit = json.loads(unit_path.read_text())
    assert unit['status'] == 'pass' and unit['tests'] == 10 and unit['failures'] == unit['errors'] == 0
    assert unit['source_unchanged'] is True
    assert unit['pre_test_source_sha256'] == unit['post_test_source_sha256']
    expected_files = {'trajectory_codec/shared_temporal.py':CODE_SHA,'tests/test_shared_temporal.py':TEST_SHA}
    for name, expected in expected_files.items():
        assert unit['post_test_source_sha256'][name] == expected
    instrumentation_path = BASE/'validation/shared-codec-hash-change-review.json'
    instrumentation = json.loads(instrumentation_path.read_text())
    assert instrumentation['status'] == 'pass' and instrumentation['after_sha256'] == CODE_SHA
    assert instrumentation['exact_reverse_of_only_hash_diagnostics_recovers_previous_source'] is True
    baseline = json.loads((BASE/'baseline.json').read_text())
    unchanged = {}
    for name in ('trajectory_codec/temporal.py','trajectory_codec/_temporal_kernels.py',
                 'trajectory_codec/api.py','trajectory_codec/container.py','trajectory_codec/mesh_archive.py'):
        unchanged[name] = sha(PRODUCT/name)
        assert unchanged[name] == baseline['sha256'][name], name
    # These checks bind reviewed call paths/guards; the explanatory review
    # below states the mathematical scope rather than claiming automated proof.
    for fragment in ('cost = 4 + tracks','cost += degree * 3 * qbytes',
                     'path_regeneration_track_intervals=regenerated_probes',
                     'times.tobytes() != record.times.tobytes()',
                     'global_entropy_optimality=False',
                     "method='dp-mixed'", "compression='none'"):
        assert fragment in source, fragment
    checks = dict(
        arc_admission='Every trajectory must admit one quantized LS polynomial on a shared interval; the native lowest-degree 0..3 proposal and source-dtype Euclidean sample test are unchanged. Native degree-zero endpoint equality preserves shared endpoint consistency.',
        additive_cost='4 bytes for one group end index + G one-byte per-track degrees + 3*w*sum(degrees) control-coordinate bytes. Seeds, clocks and fixed records do not depend on path. This is an additive pre-entropy objective over the admitted finite DAG.',
        k_best='The frame/rank DP keeps K best additive paths with stable count/predecessor/rank ties. Short signals enumerate all intervals; longer signals reuse the native bounded interval family. The unchanged quantized endpoints and one LS proposal per degree do not form a coefficient-feasibility oracle.',
        packet_reranking='Each admitted K-best path is materialized and compressed as a complete Zstd3 group packet. Strictly smaller complete bytes win; rank-zero witness is retained. Candidate, seed and selected group hashes bind actual packets. Complete field packets are formed for both selected groups and exact additive seeds, with explicit field fallback and SHA witnesses for both returned and additive fields. No entropy-global optimum is claimed.',
        fair_controls='Independent greedy and DP call unchanged temporal.encode with the same original consecutive row groups, group size<=32, q ratio, max span, canonical origin and integer-width rule. They retain native numerical reconstruction but share a neutral dp-mixed decoder header and identical outer group/mesh framing. Shared knots necessarily change inner breakpoint/index storage.',
        hard_error_and_scope='Original positions, source dtype and exact clock remain the acceptance target. This representation is C0; no tangent, between-sample error or C1 continuity guarantee is introduced. Full fresh decode/source acceptance remains the external study requirement.',
        resource_accounting='Shape/workspace preflight precedes whole-group numerical allocations. Both admitted graph calls and every K-path control regeneration charge probes and conservative eight sample visits per span sample under cumulative field caps. K<=8,G<=32,T<=512, archive<=64MiB, workspace<=256MiB; hard process CPU/address-space/wall supervision remains authoritative for compiled loops.',
        decoder='Fixed kind/method whitelist; exact shape/dtype, segment coverage, degree/control ranges, visibility, nested offsets, CRC/raw extent, finite q/origin/results and bitwise group-clock identity are checked. Mesh topology is lossless in original vertex order. No archive-directed imports or program paths are executed.',
        memory='Group T^2 arc/degree tables and K states are bounded; field estimates cover retained selected/seed packet buffers and framing copies. Decoders preflight dense output plus live decompression/nested framing before allocation. Estimates exclude caller-owned input and JIT/interpreter runtime, which are covered by separate process caps.',
        interpretation='This experiment tests grouped sharing plus finite packet reranking. DP versus shared-additive and shared-additive versus shared-entropy are distinct comparisons. Complete-byte benefits must be measured; additive path optimality does not imply global entropy or general algorithmic novelty.')
    u = resource.getrusage(resource.RUSAGE_SELF)
    receipt = dict(schema=1,status='pass',review_type='Independent static source/contract review with exact existing synthetic-test binding',
        reviewed_module_sha256=CODE_SHA,reviewed_test_sha256=TEST_SHA,
        reviewer_source_sha256=sha(__file__),unit_test_receipt_sha256=sha(unit_path),
        encoder_only_hash_instrumentation_review_sha256=sha(instrumentation_path),
        unchanged_native_helpers=unchanged,checks=checks,
        findings_resolved=[
            dict(issue='K-path control regeneration initially omitted from fit counters/caps',resolution='Final source charges admission and regeneration separately and reports their sum before each reranking refit'),
            dict(issue='Numeric equality of group clocks ignored signed-zero bit differences',resolution='Final source checks dtype/shape and exact clock bytes; malformed signed-zero test retained'),
            dict(issue='Float64 range comparison could admit int64 2^62+1 after rounding',resolution='Final source uses exact integer range comparisons; malformed integer-control test retained')],
        blocking_findings=[],numerical_fits_run_by_reviewer=0,original_data_arrays_loaded=False,
        one_cpu=True,address_space_bytes=256<<20,cpu_limit_seconds=30,
        elapsed_seconds=time.monotonic()-began,cpu_seconds=u.ru_utime+u.ru_stime,
        peak_individual_rss_mib=u.ru_maxrss/1024)
    assert sha(module) == CODE_SHA and sha(tests) == TEST_SHA
    output=BASE/'validation/shared-codec-contract-review.json'
    output.write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    print(json.dumps(dict(status='pass',module_sha256=CODE_SHA,receipt_sha256=sha(output),
                         numerical_fits=0,blocking_findings=0),indent=2))

if __name__ == '__main__':
    main()
