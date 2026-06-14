import socket

s = socket.socket()
s.bind(("127.0.0.1", 2000))
s.listen(1)

print("✅ Server started...")

conn, addr = s.accept()
print("Client connected:", addr)

while True:
    data = conn.recv(1024)
    if not data:
        break
    print("📩 Received:", data.decode())