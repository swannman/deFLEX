#!/usr/bin/env python3
# Comprehensive P25 TSBK (Trunking Signaling Block) decoder -- the "metadata firehose". Decodes the
# full outbound (OSP) opcode set from a CRC-valid 10-byte TSBK (opcode, mfid, 8 arg bytes), matching
# op25 tk_p25.py field layouts. Yields structured events: voice grants (talkgroup + source radio ID
# + EMERGENCY + ENCRYPTED flags from the service options), group affiliations (unit->talkgroup),
# unit/location registration (who's on the system), SNDCP data-channel grants (data activity +
# data channel), and system topology (RFSS/site/network/adjacent/secondary CC, time). This metadata
# is in the CLEAR even when the voice payload is encrypted -> a full activity map of the system.
OSP={0x00:"GRP_V_GRANT",0x02:"GRP_V_GRANT_UPD",0x03:"GRP_V_GRANT_UPD_EXP",0x04:"UU_V_GRANT",
     0x05:"UU_ANSWER_REQ",0x06:"UU_V_GRANT_UPD",0x08:"TELE_INT_V_GRANT",0x09:"TELE_INT_V_GRANT_UPD",
     0x14:"SNDCP_DATA_GRANT",0x15:"SNDCP_DATA_PAGE_REQ",0x16:"SNDCP_DATA_CH",0x18:"STATUS_UPDATE",
     0x1a:"STATUS_QUERY",0x1c:"MESSAGE_UPDATE",0x1d:"RADIO_MON_CMD",0x1e:"CALL_ALERT_ACK",
     0x1f:"CALL_ALERT",0x20:"ACK_RSP_FNE",0x24:"EXT_FNC_CMD",0x27:"DENY_RSP",0x28:"GRP_AFF_RSP",
     0x29:"SCCB_EXP",0x2a:"GRP_AFF_Q",0x2b:"LOC_REG_RSP",0x2c:"U_REG_RSP",0x2d:"U_REG_CMD",
     0x2f:"U_DEREG_ACK",0x30:"SYNC_BCST",0x33:"IDEN_UP_TDMA",0x34:"IDEN_UP_VU",0x35:"TIME_DATE",
     0x36:"ROAM_ADDR_CMD",0x38:"SYS_SRV_BCST",0x39:"SCCB",0x3a:"RFSS_STS",0x3b:"NET_STS",
     0x3c:"ADJ_STS",0x3d:"IDEN_UP",0x3e:"PROTECTION_PARM"}

def _u16(b,i): return (b[i]<<8)|b[i+1]
def _u24(b,i): return (b[i]<<16)|(b[i+1]<<8)|b[i+2]

def parse(blk):
    """blk: 10 ints (opcode byte, mfid, 8 arg bytes). Returns an event dict (always includes
    op/opname/mfid), with decoded fields for known opcodes."""
    b=blk; op=b[0]&0x3f; mfid=b[1]
    e={"op":op,"opname":OSP.get(op,"OSP_0x%02X"%op),"mfid":mfid}
    if op in (0x00,0x04,0x08):                                  # voice grants (grp / unit-unit / phone)
        opts=b[2]
        e.update(kind="grant",ch=_u16(b,3),tg=_u16(b,5),unit=_u24(b,7),
                 emergency=bool(opts>>7&1),encrypted=bool(opts>>6&1),duplex=bool(opts>>5&1),
                 priority=opts&0x7)
    elif op==0x02 and mfid!=0x90:                              # grant update (two TG/chan pairs)
        e.update(kind="grant_upd",ch=_u16(b,2),tg=_u16(b,4),ch2=_u16(b,6),tg2=_u16(b,8))
    elif op==0x03 and mfid==0:                                 # grant update explicit
        opts=b[2]; e.update(kind="grant",ch=_u16(b,4),tg=_u16(b,8),encrypted=bool(opts>>6&1),emergency=bool(opts>>7&1))
    elif op==0x14:                                             # SNDCP data channel grant (data call)
        e.update(kind="data_grant",ch=_u16(b,3),unit=_u24(b,7))
    elif op==0x16:                                             # SNDCP data channel announcement
        e.update(kind="data_ch",ch=_u16(b,4),ch2=_u16(b,6))
    elif op==0x28:                                             # group affiliation response
        e.update(kind="affiliation",aff_group=_u16(b,3),group=_u16(b,5),unit=_u24(b,7))
    elif op==0x2b:                                             # location registration response
        e.update(kind="loc_reg",group=_u16(b,3),unit=_u24(b,7))
    elif op==0x2c:                                             # unit registration response
        e.update(kind="unit_reg",sysid=((b[2]&0xf)<<8)|b[3],unit=_u24(b,7))
    elif op==0x2f:                                             # unit de-registration
        e.update(kind="unit_dereg",unit=_u24(b,7))
    elif op in (0x18,0x1c,0x1a):                               # status / message update (rare on OSP)
        e.update(kind="status_msg",unit=_u24(b,7),value=_u16(b,5))
    elif op==0x1f:                                             # call alert (page)
        e.update(kind="call_alert",target=_u24(b,4),unit=_u24(b,7))
    elif op==0x24:                                             # extended function (radio inhibit etc.)
        e.update(kind="ext_func",func=b[2],arg=_u24(b,3),unit=_u24(b,7))
    elif op==0x3a:                                             # RFSS status
        e.update(kind="rfss",rfss=b[3],site=b[4])
    elif op==0x3b:                                             # network status (WACN/SYSID)
        A=_u24(b,2)<<24|_u24(b,5); e.update(kind="net",wacn=(A>>16)&0xFFFFF,sysid=(A>>4)&0xFFF)
    elif op==0x3c:                                             # adjacent site status
        e.update(kind="adjacent",rfss=b[3],site=b[4],ch=_u16(b,6))
    elif op in (0x29,0x39):                                    # secondary control channel
        e.update(kind="secondary_cc",ch=_u16(b,4))
    elif op==0x38:                                             # system service broadcast
        e.update(kind="sys_service",avail=_u24(b,2),supported=_u24(b,5))
    elif op in (0x33,0x34,0x3d):                               # band-plan identifier updates
        e.update(kind="iden")
    return e
