from concurrent.futures import ThreadPoolExecutor
import time

def task(name):
    print("func-",name,"started")
    time.sleep(5)  # blocks this helper, others keep going
    return f"Task-{name}"

with ThreadPoolExecutor(max_workers=3) as pool:
    results = list(pool.map(task, ["A", "B", "C"]))
print(results)
