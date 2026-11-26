import time, urllib.request

for host in ["localhost", "127.0.0.1"]:
    t0 = time.perf_counter()
    urllib.request.urlopen(f"http://{host}:11434/api/version").read()
    print(f"{host:10s} {(time.perf_counter() - t0) * 1000:7.1f} ms")
