"""One-time source derivation. The inherited file is read and never changed."""
from pathlib import Path
root=Path(__file__).resolve().parents[1]
text=(root/'scripts/run_n39.py').read_text()
text=text.replace('from n39_common import *','from n40_common import *')
text=text.replace('.cache/n39_resume','.cache/n40_resume').replace('.cache/n39_states','.cache/n40_states')
text=text.replace("if ep == 1:\n                    norms = {}", "if ep <= 3:\n                    norms = {}")
start=text.index("        if cell == 'D0' and s == 2024 and stage == 'screen':")
end=text.index("        cwrite(run / 'metrics_by_battery.csv'",start)
text=text[:start]+'''        if cell in ('E0','E1','E2') and s == 2024 and stage == 'screen':
            ref_stage, ref_cell = {'E0':('screen','D0'),'E1':('revision','D1R'),'E2':('revision','D3R')}[cell]
            reference_path = ROOT / 'results/n39' / ref_stage / ref_cell / taskname(task) / 'seed2024/manifest.json'
            reference = json.loads(reference_path.read_text())['summary_row']
            difference = abs(row['inner_holdout_mape_percent'] - reference['inner_holdout_mape_percent'])
            assert difference < 1e-6, 'N39_REPRODUCTION_GATE_FAILED'
            assert row['selected_state_hash'] == reference['selected_state_hash'], 'N39_CHECKPOINT_REPRODUCTION_FAILED'
            manifest['baseline_reproduction'] = {'reference_path':str(reference_path.relative_to(ROOT)),
                'metric_absolute_difference_pp':difference,'selected_state_exact_match':True}
'''+text[end:]
text=text.replace("default=['D0', 'D1', 'D2', 'D3']", "default=['E0','E1','E2','E3','E4','E5']")
text=text.replace("task = TASKS[i]", "task = (lock['tasks'] + lock['extra_source_internal_tasks'])[i]")
(root/'scripts/run_n40.py').write_text(text,encoding='utf-8')
