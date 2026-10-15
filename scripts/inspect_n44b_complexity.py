"""Static module parameter accounting, not inference timing or trained evidence."""
from collections import defaultdict
import n44b_common as c

def main():
    model=c.NativeBMF(c.native_config())
    groups=defaultdict(int)
    for name,param in model.named_parameters():
        groups[name.split('.')[0]]+=param.numel()
    training_only=['trajectory_encoder','trajectory_decoder','life_predictor']
    result={'scope':'untrained static parameter counts; not FLOPs, timing, or mechanism evidence',
        'total_native_parameters':sum(groups.values()),'groups':dict(groups),
        'training_only_modules':training_only,
        'inference_graph_parameters':sum(v for k,v in groups.items() if k not in training_only),
        'candidate_additional_parameters':4320,
        'condition_input':'constant zeros; some scalar weights have zero gradient despite belonging to the graph'}
    c.jwrite(c.ROOT/'report/n44_bmf_core/COMPLEXITY.json',result)
    print(c.json.dumps(result))

if __name__=='__main__':main()
