import n5r_pipeline

if __name__ == "__main__":
    status = n5r_pipeline.run_reports({}, {}, {"artifacts": {}})
    print(status)
