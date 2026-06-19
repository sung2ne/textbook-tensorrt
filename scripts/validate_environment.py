import subprocess
import sys

REQUIRED_DRIVER = (550, 54, 14)   # TensorRT 10.2+ 최소 요구

def parse_driver_version(ver_str: str):
    parts = ver_str.strip().split(".")
    return tuple(int(p) for p in parts[:3])

def main():
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        print("오류: nvidia-smi를 찾을 수 없습니다. GPU 드라이버를 설치하세요.")
        sys.exit(1)

    driver_ver = parse_driver_version(result.stdout.split("\n")[0])
    print(f"현재 드라이버: {'.'.join(str(v) for v in driver_ver)}")
    print(f"최소 요구사항: {'.'.join(str(v) for v in REQUIRED_DRIVER)}")

    if driver_ver >= REQUIRED_DRIVER:
        print("호환성 검사 통과.")
    else:
        print("경고: 드라이버 버전이 낮습니다. TensorRT 10.x 동작 보장 안 됨.")
        sys.exit(1)

main()
