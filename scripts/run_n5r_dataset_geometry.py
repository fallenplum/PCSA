from n5r_pipeline import run_lifetime, run_dataset_geometry

if __name__ == "__main__":
    run_dataset_geometry(run_lifetime()["state"])
