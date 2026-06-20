#!/usr/bin/env python3
# Interpret a decoded P25 data PDU (header block + payload bytes from p25_data.decode_pdus) up the
# stack: PDU header (format/SAP/MFID/LLID) -> SNDCP packet data -> IP/UDP -> LRRP (location). P25
# PDU formats (TIA-102.BAAA): fmt 0x15 unconfirmed MBT, 0x17 alternate MBT (response/trunking),
# confirmed/unconfirmed data; SAP 61 = trunking control, SAP 4 = packet data / others = data
# services. LRRP (Motorola location) rides over UDP in the IP payload, lat/lon as 32-bit fixed point.
def parse_pdu(header, payload):
    h=header; fmt=h[0]&0x1f; sap=h[1]&0x3f; mfid=h[2]; blks=h[6]&0x7f
    llid=(h[3]<<16)|(h[4]<<8)|h[5]                    # logical link / dest addr
    out={"fmt":fmt,"sap":sap,"mfid":mfid,"blks":blks,"llid":llid,
         "kind":{0x15:"unconfirmed_MBT",0x17:"alt_MBT",0x16:"confirmed_data",
                 0x06:"response",0x05:"packet_data"}.get(fmt,"fmt0x%02x"%fmt)}
    p=bytes(payload or [])
    out["payload_hex"]=p.hex()
    # MBT trunking message (SAP 61): the alt-MBT opcode is in header[7]
    if sap==61:
        out["mbt_opcode"]=h[7]&0x3f; out["layer"]="MBT_trunking"
        return out
    # look for an IP datagram in the payload (SNDCP-conveyed)
    ip=_find_ip(p)
    if ip:
        out["layer"]="IP"; out.update(ip)
        lrrp=_parse_lrrp(ip.get("udp_payload",b""))
        if lrrp: out["lrrp"]=lrrp; out["layer"]="LRRP"
    else:
        out["layer"]="SNDCP/unknown"
    return out

def _find_ip(p):
    # scan for an IPv4 header (version 4, sane header len + total len) anywhere in the payload
    for off in range(0,max(0,len(p)-20)):
        b=p[off]
        if (b>>4)!=4: continue
        ihl=(b&0xf)*4
        if ihl<20 or off+ihl>len(p): continue
        tot=(p[off+2]<<8)|p[off+3]
        if tot<ihl or off+tot>len(p)+4: continue
        proto=p[off+9]; src=".".join(str(x) for x in p[off+12:off+16]); dst=".".join(str(x) for x in p[off+16:off+20])
        r={"ip_off":off,"ip_proto":proto,"ip_src":src,"ip_dst":dst,"ip_total":tot}
        if proto==17 and off+ihl+8<=len(p):           # UDP
            u=off+ihl; r["udp_sport"]=(p[u]<<8)|p[u+1]; r["udp_dport"]=(p[u+2]<<8)|p[u+3]
            ulen=(p[u+4]<<8)|p[u+5]; r["udp_payload"]=p[u+8:u+max(8,ulen)]
        return r
    return None

def _parse_lrrp(u):
    # LRRP location report: look for the position element and decode lat/lon (32-bit fixed point,
    # deg = val * 180 / 2^31 for lat, * 360 / 2^32 for lon per common Moto LRRP encodings).
    if not u or len(u)<10: return None
    for off in range(0,len(u)-8):
        # heuristic: a 4-byte lat then 4-byte lon that fall in valid ranges
        lat_raw=int.from_bytes(u[off:off+4],"big",signed=True)
        lon_raw=int.from_bytes(u[off+4:off+8],"big",signed=True)
        lat=lat_raw*(180.0/2**31); lon=lon_raw*(360.0/2**32)
        if 45.0<lat<49.5 and -125.0<lon<-120.0:        # WA-state bounding box (PSERN region)
            return {"lat":round(lat,6),"lon":round(lon,6),"off":off}
    return None

if __name__=="__main__":
    import sys, json
    # demo: decode PDUs from a data baseband and interpret each
    import numpy as np, p25_data as D
    y=np.fromfile(sys.argv[1],dtype=np.complex64)
    r=D.decode_pdus(y)
    print("PDUs (header CRC ok): %d"%len(r["pdus"]))
    for p in r["pdus"]:
        info=parse_pdu(p["header"], p.get("payload"))
        print(json.dumps(info))
