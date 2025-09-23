import os

files = os.listdir('./data')

script = open('test_script.sh', 'w')

for file in files:
    script.write(f"python calibration.py 'data/{file}' --reps 5000 --savefig False\n")

script.close()

print(files)