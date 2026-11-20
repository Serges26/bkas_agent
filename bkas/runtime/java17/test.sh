#!/bin/sh
set -eu
mkdir -p /logs/verifier
chmod 700 /logs/verifier
printf '0\n' > /logs/verifier/reward.txt

classes=/tmp/bkas-java-classes
mkdir -m 755 "$classes"
find /app -type f -name '*.java' -exec /opt/java/openjdk/bin/javac \
    -J-XX:ActiveProcessorCount=1 -J-XX:+UseSerialGC -proc:none --release 17 -encoding UTF-8 \
    -d "$classes" /tests/BkasChecks.java '{}' +
exec /usr/local/bin/python3 -I -B /tests/runner.py
