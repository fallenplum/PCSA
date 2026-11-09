from . import controller, common as c

def main():
    controller.main()
    c.verify_source_seal()
    from .evaluate import eval_one
    for unit in c.units():
        print('UNIFIED_QUERY_EVALUATION',unit['name'],flush=True)
        eval_one(unit)
    from .report import generate
    generate()
    c.write(c.PRIVATE/'STATE.json',dict(status='ALL30_QUERY_AND30_REUSED_FLOW_UNITS_REPORTED',main_units=60))

if __name__=='__main__':main()
