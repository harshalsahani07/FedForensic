"""Build a deterministic, offline IoT forensics fixture with inert payloads."""

from pathlib import Path

from scapy.all import Ether, ICMP, IP, TCP, UDP, wrpcap


DEMO_PCAP = Path(__file__).resolve().parent / "data" / "processed" / "demo_iot_attack.pcap"
START_TIME = 1796083200


def _frame(offset, source, destination, segment):
    packet = Ether(src="02:00:00:00:00:01", dst="02:00:00:00:00:02") / IP(
        src=source, dst=destination
    ) / segment
    packet.time = START_TIME + offset
    return packet


def _tcp_session(offset, source, destination, source_port, destination_port, payloads):
    client = {"sport": source_port, "dport": destination_port}
    server = {"sport": destination_port, "dport": source_port}
    yield _frame(offset, source, destination, TCP(**client, flags="S", seq=100))
    yield _frame(offset + 0.01, destination, source, TCP(**server, flags="SA", seq=200, ack=101))
    yield _frame(offset + 0.02, source, destination, TCP(**client, flags="A", seq=101, ack=201))
    sequence = 101
    for index, payload in enumerate(payloads):
        timestamp = offset + 0.03 + index * 0.01
        yield _frame(timestamp, source, destination, TCP(**client, flags="PA", seq=sequence, ack=201) / payload)
        sequence += len(payload)
        yield _frame(timestamp + 0.001, destination, source, TCP(**server, flags="A", seq=201, ack=sequence))


def _mqtt_string(value):
    return len(value).to_bytes(2, "big") + value


def _mqtt_frame(control, body):
    return bytes((control, len(body))) + body


def generate_demo_pcap(path: Path = DEMO_PCAP) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    observer, gateway, broker, archive = "192.0.2.40", "198.51.100.20", "198.51.100.30", "203.0.113.70"
    packets = [
        _frame(index * 0.04, observer, gateway, TCP(sport=40000 + index, dport=port, flags="S"))
        for index, port in enumerate((22, 80, 443, 554, 1883, 8080))
    ]
    request = b"GET /diagnostics?scenario=sql-injection HTTP/1.1\r\nHost: gateway.example\r\n\r\n"
    packets.extend(_tcp_session(10, observer, gateway, 41000, 80, [request]))

    connect = _mqtt_frame(0x10, _mqtt_string(b"MQTT") + b"\x04\x02\x00\x3c" + _mqtt_string(b"sensor-gw-1"))
    subscribe = _mqtt_frame(0x82, b"\x00\x01" + _mqtt_string(b"$SYS/#") + b"\x00")
    publish = _mqtt_frame(0x30, _mqtt_string(b"factory/plc/cmd") + b"DEMO_C2_COMMAND_REDACTED")
    packets.extend(_tcp_session(20, gateway, broker, 42000, 1883, [connect, subscribe, publish]))

    coap = b"\x40\x02\x00\x01\xb8firmware\x03ota\xffdemo-firmware-metadata"
    packets.append(_frame(30, observer, gateway, UDP(sport=43000, dport=5683) / coap))
    packets.append(_frame(30.02, gateway, observer, UDP(sport=5683, dport=43000) / b"\x60\x44\x00\x01"))

    transfer = b"demo-telemetry-record\n" * 60
    packets.extend(_tcp_session(40, gateway, archive, 44000, 9000, [transfer] * 32))
    for index in range(64):
        offset = 50 + index * 0.001
        packets.append(_frame(offset, "192.0.2.51", gateway, UDP(sport=45000, dport=9001) / (b"U" * 80)))
        packets.append(_frame(offset + 0.0004, "192.0.2.52", gateway, ICMP(id=1, seq=index) / (b"I" * 56)))

    wrpcap(str(path), packets)
    return path


if __name__ == "__main__":
    print(f"Wrote {generate_demo_pcap()}")
