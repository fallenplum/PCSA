from n5r_pipeline import run_lifetime, run_prototypes

if __name__ == "__main__":
    run_prototypes(run_lifetime()["state"])
