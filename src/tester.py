import subprocess

def get_available_cameras(self):
    """Query available cameras from connected device"""
    try:
        result = subprocess.run(
            ["scrcpy", "--list-cameras"],
            capture_output=True, text=True, timeout=5
        )
        cameras = []
        for line in result.stdout.splitlines():
            if "--camera-id=" in line:
                cameras.append(line.strip())
        return cameras
    except Exception as e:
        self.log(f"Failed to query cameras: {e}")
        return []
    
print(get_available_cameras(None ))