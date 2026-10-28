"""Recover original MATR policy strings without downloading entire MAT batches.

This standalone metadata utility is never imported by the experiment/trainer.
It reads only HDF5 policy_readable and optional static barcode references. Every
HTTP request must honor Range and retain the same source ETag and file size.
"""
from __future__ import annotations
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import time

import h5py
import numpy as np
import requests

SOURCES = (
    (1,"2017-05-12_batchdata_updated_struct_errorcorrect.mat","https://data.matr.io/1/api/v1/file/5c86c0b5fa2ede00015ddf66/download"),
    (2,"2017-06-30_batchdata_updated_struct_errorcorrect.mat","https://data.matr.io/1/api/v1/file/5c86bf13fa2ede00015ddd82/download"),
    (3,"2018-04-12_batchdata_updated_struct_errorcorrect.mat","https://data.matr.io/1/api/v1/file/5c86bd64fa2ede00015ddbb2/download"),
)
CONTINUATIONS = {"b2c7":"b1c0","b2c8":"b1c1","b2c9":"b1c2","b2c15":"b1c3","b2c16":"b1c4"}
AUTHOR_LOADER = "https://github.com/microsoft/BatteryML/blob/2861ae3b8c79938c7fc8e6fe9986b799ca71c7dd/batteryml/preprocess/preprocess_MATR.py"
DOWNLOAD_REGISTRY = "https://github.com/microsoft/BatteryML/blob/2861ae3b8c79938c7fc8e6fe9986b799ca71c7dd/batteryml/preprocess/download.py"


def require(ok,why):
    if not ok:raise RuntimeError(why)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+".tmp")
    temp.write_text(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2)+"\n",encoding="utf-8",newline="\n")
    temp.replace(path)


class HTTPRangeReader(io.RawIOBase):
    """Seekable, bounded, persisted byte ranges for the HDF5 file-object driver."""
    def __init__(self,url,cache_dir,*,block_size=65536,max_bytes=8*1024*1024,timeout=20):
        self.url=url;self.cache_dir=Path(cache_dir);self.cache_dir.mkdir(parents=True,exist_ok=True)
        self.block_size=block_size;self.max_bytes=max_bytes;self.timeout=timeout
        self.session=requests.Session();self.position=0;self.memory={};self.records=[]
        self.downloaded_bytes=0;self.size=None;self.etag=None;self.final_url=None
        self._get_block(0)

    def readable(self):return True
    def seekable(self):return True
    def writable(self):return False
    def tell(self):return self.position

    def seek(self,offset,whence=os.SEEK_SET):
        if whence==os.SEEK_SET:pos=offset
        elif whence==os.SEEK_CUR:pos=self.position+offset
        elif whence==os.SEEK_END:pos=self.size+offset
        else:raise ValueError("INVALID_SEEK_WHENCE")
        require(0<=pos<=self.size,"RANGE_SEEK_OUTSIDE_FILE")
        self.position=pos;return pos

    def readinto(self,buffer):
        result=self.read(len(buffer));buffer[:len(result)]=result;return len(result)

    def read(self,size=-1):
        require(size is not None and size>=0,"UNBOUNDED_REMOTE_READ_FORBIDDEN")
        size=min(size,self.size-self.position)
        chunks=[]
        while size:
            block=self.position//self.block_size;within=self.position%self.block_size
            value=self._get_block(block);count=min(size,len(value)-within)
            require(count>0,"EMPTY_RANGE_READ")
            chunks.append(value[within:within+count]);size-=count;self.position+=count
        return b"".join(chunks)

    def _get_block(self,index):
        if index in self.memory:return self.memory[index]
        start=index*self.block_size
        end=start+self.block_size-1 if self.size is None else min(self.size-1,start+self.block_size-1)
        require(self.downloaded_bytes+(end-start+1)<=self.max_bytes,"METADATA_BYTE_BUDGET_EXHAUSTED")
        response=self.session.get(self.url,headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"},
                                  stream=True,timeout=self.timeout)
        try:
            require(response.status_code==206,"SERVER_DID_NOT_HONOR_RANGE")
            match=re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",response.headers.get("Content-Range",""))
            require(match is not None,"MISSING_EXACT_CONTENT_RANGE")
            a,b,total=map(int,match.groups())
            require(a==start and b==end and total>end,"UNEXPECTED_REMOTE_RANGE")
            etag=response.headers.get("ETag")
            require(bool(etag),"SOURCE_ETAG_REQUIRED")
            if self.size is None:self.size=total;self.etag=etag;self.final_url=response.url
            require(total==self.size and etag==self.etag and response.url==self.final_url,"REMOTE_OBJECT_IDENTITY_CHANGED")
            data=response.raw.read(end-start+2)
            require(len(data)==end-start+1,"RANGE_BYTE_COUNT_CHANGED")
            self.downloaded_bytes+=len(data)
        finally:response.close()
        path=self.cache_dir/f"block_{index:08x}.bin"
        if path.exists():require(path.read_bytes()==data,"PERSISTED_METADATA_RANGE_CHANGED")
        else:path.write_bytes(data)
        self.memory[index]=data
        self.records.append({"start":start,"end":end,"bytes":len(data),"file":path.name,"sha256":sha(path)})
        return data

    def close(self):
        self.session.close();super().close()

    def receipt(self):
        return {"url":self.url,"final_url":self.final_url,"full_file_bytes":self.size,"source_etag":self.etag,
            "downloaded_range_bytes":self.downloaded_bytes,"maximum_bytes":self.max_bytes,
            "block_size":self.block_size,"ranges":self.records,"whole_file_sha256_verified":False}


def decode_matlab_chars(value):
    a=np.asarray(value)
    require(a.dtype.kind in "ui" and a.dtype.itemsize==2,"MATLAB_UINT16_STATIC_STRING_EXPECTED")
    text=a.astype("<u2",copy=False).tobytes().decode("utf-16-le")
    require("\0" not in text and all(ord(c)<128 for c in text),"UNEXPECTED_POLICY_STRING_ENCODING")
    return text


def recover_batch(batch,filename,url,directory):
    cache=Path(directory)/f"batch{batch}_metadata_ranges"
    reader=HTTPRangeReader(url,cache)
    rows=[];paths=[]
    try:
        with h5py.File(reader,"r") as source:
            group=source["batch"]
            refs=group["policy_readable"]
            paths.append("batch/policy_readable")
            require(refs.ndim==2 and refs.shape[1]==1,"ORIGINAL_MATR_POLICY_REFERENCE_SHAPE_CHANGED")
            for i in range(refs.shape[0]):
                dataset=source[refs[i,0]]
                policy=decode_matlab_chars(dataset[:])
                paths.append(dataset.name)
                key=f"b{batch}c{i}"
                rows.append({"original_batch_cell_id":key,"processed_cell_id":"MATR_"+key+".pkl",
                    "physical_cell_id":CONTINUATIONS.get(key,key),"policy_original":policy,
                    "original_batch":batch,"original_policy_index":i,"hdf5_dataset":dataset.name,
                    "source_original_filename":filename,"source_url":url,
                    "source_etag":reader.etag,"derivation":"direct_original_HDF5_policy_readable_reference"})
        receipt=reader.receipt()
    finally:
        reader.close()
    result={"status":"RECOVERED","batch":batch,"policies":rows,"policy_count":len(rows),
        "accessed_hdf5_paths":paths,"static_policy_only":True,
        "summary_curves_cycle_life_targets_or_model_metrics_read":False,"range_source":receipt}
    write(Path(directory)/f"batch{batch}_original_policies.json",result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root",required=True,type=Path)
    parser.add_argument("--batches",nargs="+",choices=["1","2","3"],default=["1","2","3"])
    args=parser.parse_args()
    directory=args.dataset_root/"MATR_policy_metadata_20261029"
    directory.mkdir(parents=True,exist_ok=True)
    receipts=[]
    for b,filename,url in SOURCES:
        if str(b) not in args.batches:continue
        path=directory/f"batch{b}_original_policies.json"
        if path.exists():
            result=json.loads(path.read_text(encoding="utf-8"))
            require(result["status"]=="RECOVERED" and result["range_source"]["url"]==url,"EXISTING_POLICY_RECEIPT_IDENTITY_CHANGED")
            for block in result["range_source"]["ranges"]:
                require(sha(directory/f"batch{b}_metadata_ranges"/block["file"])==block["sha256"],"CACHED_METADATA_RANGE_HASH_CHANGED")
        else:
            result=recover_batch(b,filename,url,directory)
        receipts.append({"batch":b,"status":result["status"],"policies":result["policy_count"],
            "file":path.name,"sha256":sha(path),"downloaded_range_bytes":result["range_source"]["downloaded_range_bytes"],
            "source_full_file_bytes":result["range_source"]["full_file_bytes"]})
        print(json.dumps(receipts[-1]),flush=True)
    write(directory/"RECOVERY_INDEX.json",{"status":"COMPLETE" if len(receipts)==3 else "PARTIAL",
        "batches":receipts,"official_download_registry":DOWNLOAD_REGISTRY,"official_index_mapping_loader":AUTHOR_LOADER,
        "physical_continuations":CONTINUATIONS,"new_training_or_cohort_changes":False,
        "future_values_used_for_policy_mapping":False,"created_unix":time.time()})


if __name__=="__main__":main()
