"""
API Pressure Test Script
Tests the /classify endpoint with concurrent requests
"""
import requests
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import json

API_BASE = "http://localhost:5000"
TEST_PAYLOAD = {"text": "我想预约心内科专家号", "modality": "text"}


def send_request(request_id):
    """Send a single classify request and return timing info"""
    start = time.time()
    try:
        response = requests.post(
            f"{API_BASE}/classify",
            json=TEST_PAYLOAD,
            timeout=30
        )
        elapsed = time.time() - start
        return {
            "id": request_id,
            "status": response.status_code,
            "elapsed": elapsed,
            "success": response.status_code == 200
        }
    except Exception as e:
        elapsed = time.time() - start
        return {
            "id": request_id,
            "status": 0,
            "elapsed": elapsed,
            "success": False,
            "error": str(e)
        }


def run_pressure_test(num_requests=10, max_workers=10):
    """Run pressure test with specified parameters"""
    print(f"Starting pressure test: {num_requests} requests, {max_workers} concurrent")
    print("-" * 60)

    # First check if API is running
    try:
        health = requests.get(f"{API_BASE}/health", timeout=5)
        print(f"API Health Check: {health.status_code} - {health.json()}")
    except Exception as e:
        print(f"ERROR: Cannot reach API at {API_BASE}")
        print("Please start the API server first: python app.py --mode api")
        return None

    # Run pressure test
    start_time = time.time()
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(send_request, i) for i in range(num_requests)]
        results = [f.result() for f in as_completed(futures)]

    total_time = time.time() - start_time

    # Analyze results
    successful = [r for r in results if r["success"]]
    failed = [r for r in results if not r["success"]]

    print(f"\nPressure Test Results")
    print("-" * 60)
    print(f"Total requests: {num_requests}")
    print(f"Successful: {len(successful)}")
    print(f"Failed: {len(failed)}")
    print(f"Total time: {total_time:.2f}s")
    if successful:
        avg_time = sum(r["elapsed"] for r in successful) / len(successful)
        max_time = max(r["elapsed"] for r in successful)
        min_time = min(r["elapsed"] for r in successful)
        print(f"Avg response time: {avg_time:.3f}s")
        print(f"Min response time: {min_time:.3f}s")
        print(f"Max response time: {max_time:.3f}s")
        print(f"Requests/sec: {num_requests / total_time:.2f}")

    if failed:
        print("\nFailed requests:")
        for r in failed:
            print(f"  Request {r['id']}: status={r['status']}, error={r.get('error', 'N/A')}")

    return {
        "total": num_requests,
        "successful": len(successful),
        "failed": len(failed),
        "total_time": total_time,
        "avg_response": sum(r["elapsed"] for r in successful) / len(successful) if successful else 0,
        "requests_per_sec": num_requests / total_time if total_time > 0 else 0
    }


if __name__ == "__main__":
    import sys
    num_requests = 10
    max_workers = 10

    if len(sys.argv) > 1:
        num_requests = int(sys.argv[1])
    if len(sys.argv) > 2:
        max_workers = int(sys.argv[2])

    results = run_pressure_test(num_requests, max_workers)

    if results is None:
        print("Pressure test failed - could not connect to API")
        sys.exit(1)

    # Write results to log
    import os
    log_dir = os.path.dirname(__file__)
    if log_dir:
        log_path = os.path.join(log_dir, "..", "data", "pressure_test.log")
    else:
        log_path = "data/pressure_test.log"
    log_path = os.path.normpath(log_path)

    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(f"Pressure Test Report\n")
        f.write(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"API Base: {API_BASE}\n")
        f.write(f"Test Payload: {json.dumps(TEST_PAYLOAD, ensure_ascii=False)}\n")
        f.write(f"\nResults:\n")
        f.write(f"  Total requests: {results['total']}\n")
        f.write(f"  Successful: {results['successful']}\n")
        f.write(f"  Failed: {results['failed']}\n")
        f.write(f"  Total time: {results['total_time']:.2f}s\n")
        f.write(f"  Avg response: {results['avg_response']:.3f}s\n")
        f.write(f"  Requests/sec: {results['requests_per_sec']:.2f}\n")

    print(f"\nReport written to {log_path}")