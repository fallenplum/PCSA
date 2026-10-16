import ctypes
from ctypes import wintypes
import json
k=ctypes.WinDLL('kernel32',use_last_error=True)
k.GetCurrentProcess.restype=wintypes.HANDLE
k.SetPriorityClass.argtypes=[wintypes.HANDLE,wintypes.DWORD]
k.SetPriorityClass.restype=wintypes.BOOL
k.GetPriorityClass.argtypes=[wintypes.HANDLE]
k.GetPriorityClass.restype=wintypes.DWORD
assert k.SetPriorityClass(k.GetCurrentProcess(),0x4000),ctypes.get_last_error()
assert k.GetPriorityClass(k.GetCurrentProcess())==0x4000
print(json.dumps({'status':'PASS','priority_class':16384,'scope':'own process only','no_training':True}))
