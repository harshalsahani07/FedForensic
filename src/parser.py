# src/parser.py
# Phase 6+7 — Full PCAP -> Deep Packet Inspection (DPI) + ML Feature Pipeline
# Goal: Read a .pcap file, reconstruct network flows, perform payload-level Deep
#       Packet Inspection (MQTT 3.1.1/5.0, CoAP RFC 7252, HTTP, DNS, threat
#       payloads), and compute the exact 35 features expected by our ML models.
#
# Author: Harshal
#
# Integration:
#   from src.parser import pcap_to_ml_features, get_pcap_summary
#   df = pcap_to_ml_features("capture.pcap")
#
# Run standalone:
#   python src/parser.py path/to/capture.pcap

import os
import re
import sys
import warnings
import math
from collections import defaultdict
from datetime import datetime

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

# -- Feature names (must match features_used.txt exactly) ---------------------
ML_FEATURES = [
    'Variance', 'ack_flag_number', 'Tot size', 'Header_Length', 'Covariance',
    'flow_duration', 'Rate', 'Srate', 'Drate', 'IAT',
    'Number', 'Weight', 'Radius', 'Magnitue',
    'fin_flag_number', 'syn_flag_number', 'rst_flag_number',
    'psh_flag_number', 'ece_flag_number', 'cwr_flag_number',
    'ack_count', 'syn_count', 'fin_count', 'rst_count',
    'TCP', 'UDP', 'ICMP', 'HTTP', 'DNS', 'HTTPS',
    'Tot sum', 'Min', 'Max', 'AVG', 'Std',
]

# Protocol port maps (used for CIC-IoT 2023 feature flags + fallback identification)
HTTP_PORTS  = {80, 8080, 8000, 8888}
HTTPS_PORTS = {443, 8443}
DNS_PORTS   = {53}
MQTT_PORTS  = {1883, 8883}
COAP_PORTS  = {5683, 5684}

# TCP flag bits (Scapy bitmask)
FLAG_FIN = 0x01
FLAG_SYN = 0x02
FLAG_RST = 0x04
FLAG_PSH = 0x08
FLAG_ACK = 0x10
FLAG_ECE = 0x40
FLAG_CWR = 0x80

# MQTT Control Packet Types (OASIS MQTT 3.1.1 / 5.0 spec)
MQTT_PACKET_TYPES = {
    1:  'CONNECT',
    2:  'CONNACK',
    3:  'PUBLISH',
    4:  'PUBACK',
    5:  'PUBREC',
    6:  'PUBREL',
    7:  'PUBCOMP',
    8:  'SUBSCRIBE',
    9:  'SUBACK',
    10: 'UNSUBSCRIBE',
    11: 'UNSUBACK',
    12: 'PINGREQ',
    13: 'PINGRESP',
    14: 'DISCONNECT',
}

# CoAP Message Types & Request/Response Codes (RFC 7252)
COAP_MSG_TYPES = {0: 'CON', 1: 'NON', 2: 'ACK', 3: 'RST'}
COAP_CODES = {
    0x01: 'GET',
    0x02: 'POST',
    0x03: 'PUT',
    0x04: 'DELETE',
    0x41: '2.01 Created',
    0x42: '2.02 Deleted',
    0x43: '2.03 Valid',
    0x44: '2.04 Changed',
    0x45: '2.05 Content',
    0x80: '4.00 Bad Request',
    0x81: '4.01 Unauthorized',
    0x84: '4.04 Not Found',
    0xA0: '5.00 Internal Error',
}

# Payload-level DPI attack signatures
_PAYLOAD_SIGNATURES = [
    (re.compile(rb'(/bin/(?:sh|bash)|busybox|wget\s+http|curl\s+http|chmod\s+\+x|nc\s+-e)', re.I),
     'Shell/Botnet command'),
    (re.compile(rb'(union\s+select|\'\s*or\s*\'?1\'?\s*=\s*\'?1|drop\s+table|;--)', re.I),
     'SQL injection pattern'),
    (re.compile(rb'(<script[^>]*>|onerror\s*=|javascript:)', re.I),
     'XSS script payload'),
    (re.compile(rb'(password\s*=|passwd\s*=|pwd\s*=|\bPASS\s+\S+)', re.I),
     'Cleartext credential'),
]


# == Step 1: Load PCAP ========================================================

def load_pcap(filepath: str):
    """Load a PCAP or PCAPNG file using scapy. Returns list of packets."""
    try:
        from scapy.all import rdpcap
    except ImportError:
        raise ImportError("scapy is not installed. Run: pip install scapy")

    if not os.path.exists(filepath):
        raise FileNotFoundError(f"PCAP file not found: {filepath}")

    ext = os.path.splitext(filepath)[1].lower()
    if ext not in ('.pcap', '.pcapng', '.cap'):
        raise ValueError(f"Unsupported file type: {ext}. Expected .pcap / .pcapng / .cap")

    print(f"[1/4] Loading PCAP: {os.path.basename(filepath)}")
    packets = rdpcap(filepath)
    print(f"      OK  {len(packets):,} packets loaded")
    return packets


# == Step 2: Extract Flows (with L4 payload bytes for DPI) ===================

def extract_flows(packets) -> dict:
    """
    Group raw packets into network flows by canonical 5-tuple key:
      (src_ip, dst_ip, proto, src_port, dst_port)

    Each flow stores a list of packet dicts including application payload bytes
    (capped at 512B/pkt) so compute_flow_features() performs real DPI.
    """
    try:
        from scapy.all import IP, TCP, UDP, ICMP
    except ImportError:
        raise ImportError("scapy is not installed.")

    flows = defaultdict(list)
    skipped = 0

    for pkt in packets:
        if not pkt.haslayer(IP):
            skipped += 1
            continue

        src_ip   = pkt[IP].src
        dst_ip   = pkt[IP].dst
        proto    = int(pkt[IP].proto or 0)      # 6=TCP, 17=UDP, 1=ICMP
        pkt_time = float(pkt.time)
        pkt_size = len(pkt)

        src_port = 0
        dst_port = 0
        flags    = 0
        hdr_len  = int(pkt[IP].ihl or 5) * 4    # IP header bytes
        payload  = b''

        if pkt.haslayer(TCP):
            src_port  = int(pkt[TCP].sport)
            dst_port  = int(pkt[TCP].dport)
            flags     = int(pkt[TCP].flags)
            hdr_len  += int(pkt[TCP].dataofs or 5) * 4
            if pkt[TCP].payload:
                payload = bytes(pkt[TCP].payload)[:512]

        elif pkt.haslayer(UDP):
            src_port  = int(pkt[UDP].sport)
            dst_port  = int(pkt[UDP].dport)
            hdr_len  += 8
            if pkt[UDP].payload:
                payload = bytes(pkt[UDP].payload)[:512]

        elif pkt.haslayer(ICMP):
            hdr_len  += 8
            if pkt[ICMP].payload:
                payload = bytes(pkt[ICMP].payload)[:256]

        if (src_ip, src_port) <= (dst_ip, dst_port):
            key       = (src_ip, dst_ip, proto, src_port, dst_port)
            direction = 'fwd'
        else:
            key       = (dst_ip, src_ip, proto, dst_port, src_port)
            direction = 'bwd'

        flows[key].append({
            'time':      pkt_time,
            'size':      pkt_size,
            'header':    hdr_len,
            'flags':     flags,
            'direction': direction,
            'payload':   payload,
        })

    total_pkts = sum(len(v) for v in flows.values())
    print(f"[2/4] Flow extraction: {len(flows):,} flows "
          f"from {total_pkts:,} IP packets  ({skipped} non-IP skipped)")
    return dict(flows)


# == Deep Packet Inspection (DPI) Decoders ====================================

def _decode_mqtt_remaining_length(payload: bytes, offset: int = 1):
    """Decode MQTT variable-length Remaining Length field (1..4 bytes)."""
    multiplier = 1
    value = 0
    pos = offset
    for _ in range(4):
        if pos >= len(payload):
            return None, pos
        encoded = payload[pos]
        value += (encoded & 0x7F) * multiplier
        pos += 1
        if (encoded & 0x80) == 0:
            return value, pos
        multiplier *= 128
    return None, pos


def _inspect_mqtt_payload(payload: bytes, port_hint: bool = False):
    """
    Deep-inspect TCP payload for OASIS MQTT wire protocol frames.
    Returns dict if MQTT signature matched, else None.
    Works on ANY port for self-describing frames (CONNECT / PUBLISH / SUBSCRIBE),
    and validates fixed frames (PINGREQ/PINGRESP/CONNACK) when on MQTT ports or exact match.
    """
    if len(payload) < 2:
        return None

    b0 = payload[0]
    pkt_type_id = (b0 >> 4) & 0x0F
    if pkt_type_id not in MQTT_PACKET_TYPES:
        return None

    rem_len, body_start = _decode_mqtt_remaining_length(payload, 1)
    if rem_len is None or rem_len < 0:
        return None

    pkt_name = MQTT_PACKET_TYPES[pkt_type_id]
    topics = []
    alerts = []
    client_id = None
    body_preview = ''

    # Type 1: CONNECT — must carry "MQTT" or "MQIsdp" protocol name
    if pkt_type_id == 1:
        if len(payload) < body_start + 6:
            return None
        proto_len = (payload[body_start] << 8) | payload[body_start + 1]
        proto_name = payload[body_start + 2 : body_start + 2 + proto_len]
        if proto_name not in (b'MQTT', b'MQIsdp'):
            return None
        # CONNECT flags + keepalive = 4 bytes after proto_name + 1B level
        cid_pos = body_start + 2 + proto_len + 4
        if len(payload) >= cid_pos + 2:
            cid_len = (payload[cid_pos] << 8) | payload[cid_pos + 1]
            cid_bytes = payload[cid_pos + 2 : cid_pos + 2 + cid_len]
            client_id = cid_bytes.decode('utf-8', errors='replace')
        return {
            'pkt_type': pkt_name,
            'topics': topics,
            'client_id': client_id,
            'alerts': alerts,
            'preview': f"CONNECT client={client_id or '?'}",
        }

    # Type 3: PUBLISH — 2B topic length + UTF-8 topic (+ 2B packet ID if QoS > 0) + message
    if pkt_type_id == 3:
        qos = (b0 >> 1) & 0x03
        if qos == 3 or len(payload) < body_start + 3:
            return None
        topic_len = (payload[body_start] << 8) | payload[body_start + 1]
        if topic_len == 0 or body_start + 2 + topic_len > len(payload):
            return None
        topic_bytes = payload[body_start + 2 : body_start + 2 + topic_len]
        # MQTT topics must be printable ASCII/UTF-8 without null bytes
        if b'\x00' in topic_bytes:
            return None
        topic = topic_bytes.decode('utf-8', errors='replace')
        # Guard against random binary noise matching length: require valid printable chars & length check
        if not port_hint and (not topic or any(ord(ch) < 32 for ch in topic)):
            return None
        if not port_hint and len(payload) != body_start + rem_len:
            return None

        topics.append(topic)
        msg_start = body_start + 2 + topic_len + (2 if qos > 0 else 0)
        msg_bytes = payload[msg_start : body_start + rem_len]
        body_preview = msg_bytes.decode('utf-8', errors='replace')[:80]
        if topic.startswith('$SYS'):
            alerts.append('MQTT $SYS broker telemetry access')
        return {
            'pkt_type': pkt_name,
            'topics': topics,
            'client_id': None,
            'alerts': alerts,
            'preview': f"PUBLISH {topic}: {body_preview}".strip(': '),
        }

    # Type 8: SUBSCRIBE — flags nibble must equal 0x02 per MQTT spec
    if pkt_type_id == 8:
        if (b0 & 0x0F) != 0x02 or len(payload) < body_start + 5:
            return None
        # Skip 2B packet identifier
        t_pos = body_start + 2
        t_len = (payload[t_pos] << 8) | payload[t_pos + 1]
        if t_len == 0 or t_pos + 2 + t_len > len(payload):
            return None
        topic = payload[t_pos + 2 : t_pos + 2 + t_len].decode('utf-8', errors='replace')
        topics.append(topic)
        if '#' in topic or '$SYS' in topic:
            alerts.append(f'MQTT wildcard recon ({topic})')
        return {
            'pkt_type': pkt_name,
            'topics': topics,
            'client_id': None,
            'alerts': alerts,
            'preview': f"SUBSCRIBE {topic}",
        }

    # Exact short fixed-header frames (PINGREQ, PINGRESP, DISCONNECT, CONNACK, PUBACK)
    if pkt_type_id in (12, 13, 14) and rem_len == 0 and len(payload) == 2 and (port_hint or (b0 & 0x0F) == 0):
        return {'pkt_type': pkt_name, 'topics': [], 'client_id': None, 'alerts': [], 'preview': pkt_name}

    if pkt_type_id in (2, 4, 5, 6, 7, 9, 11) and port_hint and len(payload) == body_start + rem_len:
        return {'pkt_type': pkt_name, 'topics': [], 'client_id': None, 'alerts': [], 'preview': pkt_name}

    return None


def _inspect_coap_payload(payload: bytes, port_hint: bool = False):
    """
    Deep-inspect UDP payload for RFC 7252 CoAP binary framing.
    Extracts Version, Msg Type (CON/NON/ACK/RST), Method/Response Code,
    Uri-Path options (Option 11), and application body after 0xFF marker.
    """
    if len(payload) < 4:
        return None

    b0 = payload[0]
    version = (b0 >> 6) & 0x03
    msg_type = (b0 >> 4) & 0x03
    tkl = b0 & 0x0F
    code = payload[1]

    if version != 1 or tkl > 8 or len(payload) < 4 + tkl:
        return None
    if code not in COAP_CODES and not port_hint:
        return None

    type_str = COAP_MSG_TYPES.get(msg_type, 'UNK')
    code_str = COAP_CODES.get(code, f"{(code >> 5)}.{(code & 0x1F):02d}")

    # Parse delta-encoded CoAP options starting after 4B header + token
    pos = 4 + tkl
    opt_num = 0
    uri_segments = []
    app_body = b''

    while pos < len(payload):
        byte = payload[pos]
        if byte == 0xFF:
            app_body = payload[pos + 1:]
            break
        delta = (byte >> 4) & 0x0F
        opt_len = byte & 0x0F
        pos += 1

        if delta == 13:
            if pos >= len(payload):
                return None
            delta = 13 + payload[pos]
            pos += 1
        elif delta == 14:
            if pos + 1 >= len(payload):
                return None
            delta = 269 + ((payload[pos] << 8) | payload[pos + 1])
            pos += 2
        elif delta == 15:
            return None

        if opt_len == 13:
            if pos >= len(payload):
                return None
            opt_len = 13 + payload[pos]
            pos += 1
        elif opt_len == 14:
            if pos + 1 >= len(payload):
                return None
            opt_len = 269 + ((payload[pos] << 8) | payload[pos + 1])
            pos += 2
        elif opt_len == 15:
            return None

        if pos + opt_len > len(payload):
            return None

        opt_num += delta
        opt_val = payload[pos : pos + opt_len]
        pos += opt_len

        if opt_num == 11:  # Uri-Path
            uri_segments.append(opt_val.decode('utf-8', errors='replace'))

    # Non-port-hint payloads require either parsed Uri-Path or exact known CoAP request/response
    if not port_hint and not uri_segments and not app_body and len(payload) > 4 + tkl:
        return None

    uri_path = '/' + '/'.join(uri_segments) if 0 < code < 32 else ''
    preview = f"{type_str} {code_str} {uri_path}".strip()
    if app_body:
        preview += f" | {app_body.decode('utf-8', errors='replace')[:50]}"

    return {
        'method': f"{type_str} {code_str}",
        'uri_path': uri_path,
        'preview': preview,
        'body': app_body,
    }


def _inspect_http_payload(payload: bytes):
    """Deep-inspect TCP payload for HTTP request/response lines."""
    m = re.match(rb'^(GET|POST|PUT|DELETE|HEAD|OPTIONS|PATCH)\s+([^\r\n]+?)\s+HTTP/\d\.\d', payload)
    if m:
        method = m.group(1).decode('ascii', errors='replace')
        path = m.group(2).decode('utf-8', errors='replace')[:80]
        return f"{method} {path}"
    if payload.startswith(b'HTTP/1.'):
        first_line = payload.split(b'\r\n', 1)[0].decode('utf-8', errors='replace')[:80]
        return first_line
    return None


def _scan_payload_threats(payload: bytes) -> list:
    """Scan raw/decoded payload bytes for common attack signatures."""
    if not payload:
        return []
    hits = []
    for regex, label in _PAYLOAD_SIGNATURES:
        if regex.search(payload):
            hits.append(label)
    return hits


def inspect_flow_dpi(proto: int, src_port: int, dst_port: int, pkts: list) -> dict:
    """
    Perform Deep Packet Inspection across all packets in a reconstructed flow.
    Combines wire-protocol parsing (MQTT, CoAP, HTTP) with payload attack scanning.
    """
    ports = {src_port, dst_port}
    mqtt_port_hint = bool(ports & MQTT_PORTS)
    coap_port_hint = bool(ports & COAP_PORTS)

    mqtt_types = []
    mqtt_topics = []
    coap_entries = []
    coap_uris = []
    http_reqs = []
    alerts = []
    samples = []
    verified_proto = None

    for pkt in pkts:
        payload = pkt.get('payload') or b''
        if not payload:
            continue

        # 1. Payload attack signature scan (applies to every protocol)
        for hit in _scan_payload_threats(payload):
            if hit not in alerts:
                alerts.append(hit)

        # 2. MQTT DPI (TCP)
        if proto == 6:
            mqtt_res = _inspect_mqtt_payload(payload, port_hint=mqtt_port_hint)
            if mqtt_res:
                verified_proto = 'MQTT'
                if mqtt_res['pkt_type'] not in mqtt_types:
                    mqtt_types.append(mqtt_res['pkt_type'])
                for t in mqtt_res['topics']:
                    if t not in mqtt_topics:
                        mqtt_topics.append(t)
                for a in mqtt_res['alerts']:
                    if a not in alerts:
                        alerts.append(a)
                if mqtt_res['preview'] and len(samples) < 3:
                    samples.append(mqtt_res['preview'])
                continue

            # 3. HTTP DPI (TCP)
            http_res = _inspect_http_payload(payload)
            if http_res:
                verified_proto = verified_proto or 'HTTP'
                if http_res not in http_reqs:
                    http_reqs.append(http_res)
                if len(samples) < 2:
                    samples.append(http_res)

        # 4. CoAP DPI (UDP)
        elif proto == 17:
            coap_res = _inspect_coap_payload(payload, port_hint=coap_port_hint)
            if coap_res:
                verified_proto = 'CoAP'
                entry = f"{coap_res['method']} {coap_res['uri_path']}".strip()
                if entry not in coap_entries:
                    coap_entries.append(entry)
                if coap_res['uri_path'] and coap_res['uri_path'] not in coap_uris:
                    coap_uris.append(coap_res['uri_path'])
                if coap_res['preview'] and len(samples) < 2:
                    samples.append(coap_res['preview'])

    is_mqtt = 1 if (verified_proto == 'MQTT' or mqtt_port_hint) else 0
    is_coap = 1 if (verified_proto == 'CoAP' or coap_port_hint) else 0

    if verified_proto:
        dpi_proto = verified_proto
        dpi_verified = 1
    elif mqtt_port_hint:
        dpi_proto = 'MQTT-TLS' if 8883 in ports else 'MQTT'
        dpi_verified = 0
    elif coap_port_hint:
        dpi_proto = 'CoAP-DTLS' if 5684 in ports else 'CoAP'
        dpi_verified = 0
    elif ports & HTTP_PORTS:
        dpi_proto = 'HTTP'
        dpi_verified = 0
    elif ports & HTTPS_PORTS:
        dpi_proto = 'HTTPS/TLS'
        dpi_verified = 0
    elif ports & DNS_PORTS:
        dpi_proto = 'DNS'
        dpi_verified = 0
    elif proto == 6:
        dpi_proto = 'TCP'
        dpi_verified = 0
    elif proto == 17:
        dpi_proto = 'UDP'
        dpi_verified = 0
    else:
        dpi_proto = 'ICMP' if proto == 1 else f'IP-{proto}'
        dpi_verified = 0

    return {
        '_is_mqtt':            is_mqtt,
        '_is_coap':            is_coap,
        '_dpi_protocol':       dpi_proto,
        '_dpi_verified':       dpi_verified,
        '_dpi_mqtt_packets':   ', '.join(mqtt_types),
        '_dpi_mqtt_topics':    ', '.join(mqtt_topics),
        '_dpi_coap_methods':   ', '.join(coap_entries),
        '_dpi_coap_uris':      ', '.join(coap_uris),
        '_dpi_http_requests':  ', '.join(http_reqs),
        '_dpi_payload_alerts': ', '.join(alerts),
        '_dpi_sample':         ' | '.join(samples)[:160],
    }


# == Step 3: Compute ML Features Per Flow =====================================

def _safe_std(vals):
    return float(np.std(vals)) if len(vals) > 1 else 0.0

def _safe_var(vals):
    return float(np.var(vals)) if len(vals) > 1 else 0.0

def _flag_count(pkts, bit):
    return sum(1 for p in pkts if (p['flags'] & bit))


def compute_flow_features(flow_key: tuple, packets: list) -> dict:
    """
    Compute all 35 ML features for a single reconstructed flow AND perform
    Deep Packet Inspection (DPI) across its packet payloads.
    """
    src_ip, dst_ip, proto, src_port, dst_port = flow_key

    pkts    = sorted(packets, key=lambda p: p['time'])
    n       = len(pkts)
    sizes   = [p['size']   for p in pkts]
    headers = [p['header'] for p in pkts]
    times   = [p['time']   for p in pkts]

    fwd_pkts = [p for p in pkts if p['direction'] == 'fwd']
    bwd_pkts = [p for p in pkts if p['direction'] == 'bwd']

    # -- Timing ---------------------------------------------------------------
    t_start       = times[0]
    t_end         = times[-1]
    flow_duration = t_end - t_start

    iats     = [times[i+1] - times[i] for i in range(n - 1)]
    iat_mean = float(np.mean(iats)) if iats else 0.0

    # -- Size stats -----------------------------------------------------------
    tot_sum  = float(sum(sizes))
    pkt_min  = float(min(sizes))
    pkt_max  = float(max(sizes))
    pkt_avg  = float(np.mean(sizes))
    pkt_std  = _safe_std(sizes)
    variance = _safe_var(sizes)

    # -- CICFlowMeter-style derived features ----------------------------------
    magnitue = math.sqrt(pkt_avg ** 2 + pkt_std ** 2)
    radius   = math.sqrt(2.0 * variance)
    weight   = tot_sum / flow_duration if flow_duration else 0.0

    if n > 1:
        indices    = np.arange(n, dtype=float)
        covariance = float(np.cov(np.array(sizes, dtype=float), indices)[0, 1])
    else:
        covariance = 0.0

    header_length = float(np.mean(headers))
    tot_size      = tot_sum

    # -- Rates ----------------------------------------------------------------
    rate  = n / flow_duration if flow_duration else 0.0
    srate = len(fwd_pkts) / flow_duration if flow_duration else 0.0
    drate = len(bwd_pkts) / flow_duration if flow_duration else 0.0

    # -- TCP flags ------------------------------------------------------------
    syn_count = _flag_count(pkts, FLAG_SYN)
    ack_count = _flag_count(pkts, FLAG_ACK)
    fin_count = _flag_count(pkts, FLAG_FIN)
    rst_count = _flag_count(pkts, FLAG_RST)
    psh_count = _flag_count(pkts, FLAG_PSH)
    ece_count = _flag_count(pkts, FLAG_ECE)
    cwr_count = _flag_count(pkts, FLAG_CWR)

    syn_flag_number = syn_count / n
    ack_flag_number = ack_count / n
    fin_flag_number = fin_count / n
    rst_flag_number = rst_count / n
    psh_flag_number = psh_count / n
    ece_flag_number = ece_count / n
    cwr_flag_number = cwr_count / n

    # -- Protocol indicators --------------------------------------------------
    is_tcp  = 1 if proto == 6  else 0
    is_udp  = 1 if proto == 17 else 0
    is_icmp = 1 if proto == 1  else 0

    ports = {src_port, dst_port}
    http  = 1 if ports & HTTP_PORTS  else 0
    https = 1 if ports & HTTPS_PORTS else 0
    dns   = 1 if ports & DNS_PORTS   else 0

    # -- Deep Packet Inspection (DPI — replaces heuristic detection) ----------
    dpi_meta = inspect_flow_dpi(proto, src_port, dst_port, pkts)
    if dpi_meta['_dpi_protocol'] == 'HTTP' and dpi_meta['_dpi_verified'] == 1:
        http = 1   # DPI catches HTTP even on non-standard ports

    return {
        # -- 35 ML features ---------------------------------------------------
        'Variance':         variance,
        'ack_flag_number':  ack_flag_number,
        'Tot size':         tot_size,
        'Header_Length':    header_length,
        'Covariance':       covariance,
        'flow_duration':    flow_duration,
        'Rate':             rate,
        'Srate':            srate,
        'Drate':            drate,
        'IAT':              iat_mean,
        'Number':           float(n),
        'Weight':           weight,
        'Radius':           radius,
        'Magnitue':         magnitue,
        'fin_flag_number':  fin_flag_number,
        'syn_flag_number':  syn_flag_number,
        'rst_flag_number':  rst_flag_number,
        'psh_flag_number':  psh_flag_number,
        'ece_flag_number':  ece_flag_number,
        'cwr_flag_number':  cwr_flag_number,
        'ack_count':        float(ack_count),
        'syn_count':        float(syn_count),
        'fin_count':        float(fin_count),
        'rst_count':        float(rst_count),
        'TCP':              float(is_tcp),
        'UDP':              float(is_udp),
        'ICMP':             float(is_icmp),
        'HTTP':             float(http),
        'DNS':              float(dns),
        'HTTPS':            float(https),
        'Tot sum':          tot_sum,
        'Min':              pkt_min,
        'Max':              pkt_max,
        'AVG':              pkt_avg,
        'Std':              pkt_std,
        # -- Metadata for dashboard display (not fed to models) ---------------
        '_src_ip':          src_ip,
        '_dst_ip':          dst_ip,
        '_proto':           proto,
        '_src_port':        src_port,
        '_dst_port':        dst_port,
        '_pkt_count':       n,
        '_flow_start_epoch': t_start,
        '_flow_start':      datetime.fromtimestamp(t_start).strftime('%H:%M:%S.%f')[:12],
        **dpi_meta,
    }


# == Step 4: Master one-call function =========================================

def pcap_to_ml_features(filepath: str, min_packets: int = 1) -> pd.DataFrame:
    """
    Master function: PCAP file -> DataFrame with 35 ML feature columns + DPI metadata.
    """
    packets = load_pcap(filepath)
    flows = extract_flows(packets)

    print(f"[3/4] Computing {len(ML_FEATURES)} ML features + DPI for {len(flows):,} flows...")
    records = []
    for key, pkt_list in flows.items():
        if len(pkt_list) < min_packets:
            continue
        try:
            records.append(compute_flow_features(key, pkt_list))
        except Exception:
            pass

    if not records:
        raise ValueError(
            "No valid flows found in the PCAP file. "
            "Make sure the file contains IP (TCP/UDP/ICMP) traffic."
        )

    df = pd.DataFrame(records)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(0, inplace=True)

    for col in ML_FEATURES:
        if col not in df.columns:
            df[col] = 0.0

    dpi_cnt = int(df['_dpi_verified'].sum()) if '_dpi_verified' in df.columns else 0
    print(f"[4/4] Done:  {len(df):,} flows  |  {len(ML_FEATURES)} ML features  |  "
          f"DPI verified={dpi_cnt}  TCP={int(df['TCP'].sum())}  UDP={int(df['UDP'].sum())}  "
          f"ICMP={int(df['ICMP'].sum())}")
    return df


def _unique_tokens(series) -> list:
    tokens = []
    for raw in series:
        for item in str(raw or '').split(','):
            clean = item.strip()
            if clean and clean not in tokens:
                tokens.append(clean)
    return tokens


def get_pcap_summary(df: pd.DataFrame) -> dict:
    """
    Return a human-readable summary dict from a pcap-derived feature DataFrame,
    including Deep Packet Inspection (DPI) decoded MQTT/CoAP/HTTP telemetry.
    """
    mqtt_topics = _unique_tokens(df['_dpi_mqtt_topics']) if '_dpi_mqtt_topics' in df.columns else []
    coap_uris   = _unique_tokens(df['_dpi_coap_uris']) if '_dpi_coap_uris' in df.columns else []
    dpi_alerts  = _unique_tokens(df['_dpi_payload_alerts']) if '_dpi_payload_alerts' in df.columns else []

    dpi_verified = int(df['_dpi_verified'].sum()) if '_dpi_verified' in df.columns else 0
    mqtt_dpi = int(((df['_dpi_protocol'] == 'MQTT') & (df['_dpi_verified'] == 1)).sum()) if '_dpi_protocol' in df.columns else 0
    coap_dpi = int(((df['_dpi_protocol'] == 'CoAP') & (df['_dpi_verified'] == 1)).sum()) if '_dpi_protocol' in df.columns else 0
    http_dpi = int(((df['_dpi_protocol'] == 'HTTP') & (df['_dpi_verified'] == 1)).sum()) if '_dpi_protocol' in df.columns else 0

    dpi_flows_preview = []
    if '_dpi_protocol' in df.columns:
        interesting = df[(df['_dpi_verified'] == 1) | (df['_dpi_payload_alerts'].astype(str) != '')]
        for _, row in interesting.head(20).iterrows():
            dpi_flows_preview.append({
                'src': f"{row.get('_src_ip', '?')}:{row.get('_src_port', 0)}",
                'dst': f"{row.get('_dst_ip', '?')}:{row.get('_dst_port', 0)}",
                'protocol': str(row.get('_dpi_protocol', '')),
                'verified': bool(row.get('_dpi_verified', 0)),
                'detail': str(row.get('_dpi_sample', '') or row.get('_dpi_mqtt_packets', '') or row.get('_dpi_coap_methods', '')),
                'alerts': str(row.get('_dpi_payload_alerts', '')),
            })

    return {
        'flow_count':        len(df),
        'pkt_count':         int(df['_pkt_count'].sum()) if '_pkt_count' in df.columns else '?',
        'tcp_flows':         int(df['TCP'].sum()),
        'udp_flows':         int(df['UDP'].sum()),
        'icmp_flows':        int(df['ICMP'].sum()),
        'http_flows':        int(df['HTTP'].sum()),
        'https_flows':       int(df['HTTPS'].sum()),
        'dns_flows':         int(df['DNS'].sum()),
        # Deep Packet Inspection (DPI) metrics
        'mqtt_flows':        int(df['_is_mqtt'].sum()) if '_is_mqtt' in df.columns else 0,
        'coap_flows':        int(df['_is_coap'].sum()) if '_is_coap' in df.columns else 0,
        'dpi_verified':      dpi_verified,
        'mqtt_dpi_verified': mqtt_dpi,
        'coap_dpi_verified': coap_dpi,
        'http_dpi_verified': http_dpi,
        'mqtt_topics':       mqtt_topics[:15],
        'coap_uris':         coap_uris[:15],
        'dpi_alerts':        dpi_alerts[:15],
        'dpi_flows_preview': dpi_flows_preview,
        # Network topology
        'unique_src_ips':    df['_src_ip'].nunique() if '_src_ip' in df.columns else '?',
        'unique_dst_ips':    df['_dst_ip'].nunique() if '_dst_ip' in df.columns else '?',
        # Flow statistics
        'avg_flow_dur_s':    round(float(df['flow_duration'].mean()), 4),
        'avg_pkt_size_b':    round(float(df['AVG'].mean()), 1),
    }


# == Standalone CLI ===========================================================

if __name__ == '__main__':
    pcap_file = sys.argv[1] if len(sys.argv) > 1 else 'data/raw/sample.pcap'

    print('=' * 55)
    print('  PCAP -> DPI + ML Feature Extractor')
    print('=' * 55)

    df = pcap_to_ml_features(pcap_file)
    summary = get_pcap_summary(df)
    print('\n-- PCAP & DPI Summary --')
    for k, v in summary.items():
        if k == 'dpi_flows_preview':
            continue
        label = k.replace('_', ' ').title()
        prefix = '🔬 ' if 'dpi' in k or 'mqtt' in k or 'coap' in k else '   '
        print(f"{prefix}{label:<26}: {v}")

    print('\n-- Feature Sample (first 3 flows) --')
    print(df[ML_FEATURES].head(3).to_string(index=False))

    out = 'data/processed/pcap_features.csv'
    df[[*ML_FEATURES, '_flow_start_epoch']].to_csv(out, index=False)
    print(f'\nSaved ML features to: {out}')
    print('=' * 55)
