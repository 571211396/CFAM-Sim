"""Parse only known, complete, official FlexNet replies. No configuration changes."""
import re
from ansys_simulation_agent.portable import ANSYS, endpoint
LMUTIL = ANSYS/"licensingclient/winx64/lmutil.exe"
ENDPOINT = endpoint()
def parse_lmstat(text, exit_code, argv):
    """Parse the reviewed complete English local lmstat -f ansys response.

    Pure/offline parser: no defaults, network calls, or inferred counts. Unknown
    layouts (including alternate checkout-row formats) block pending review.
    Parsed availability zero is valid data, but license_query must block it.
    """
    def require(condition, reason):
        if not condition: raise RuntimeError('OFFICIAL_LICENSE_QUERY_FAILED: '+reason)
    require(type(exit_code) is int and exit_code == 0, 'NONZERO_OR_INVALID_EXIT_CODE')
    require(argv == [str(LMUTIL),'lmstat','-f','ansys','-c',ENDPOINT], 'UNREVIEWED_COMMAND_FEATURE_OR_ENDPOINT')
    require(ENDPOINT == endpoint(), 'ENDPOINT_CONFIGURATION_CHANGED')
    require(isinstance(text,str) and bool(text), 'MISSING_OFFICIAL_OUTPUT')
    require(text.isascii() and all(ord(c)>=32 or c in '\r\n\t' for c in text), 'GARBLED_OR_UNREVIEWED_ENCODING')
    require(text.endswith('\n'), 'INCOMPLETE_LINE_TERMINATION')
    normalized=text.replace('\r\n','\n')
    require('\r' not in normalized, 'INVALID_LINE_ENDING')
    lines=[line.strip() for line in normalized.splitlines() if line.strip()]
    require(len(lines)>=10, 'INCOMPLETE_OFFICIAL_RESPONSE')
    match=lambda pattern,line: re.fullmatch(pattern,line,flags=re.ASCII)
    require(match(r'lmutil - Copyright \(c\) [0-9]{4}-[0-9]{4} Flexera\. All Rights Reserved\.',lines[0]), 'MISSING_OFFICIAL_BANNER')
    require(match(r'Flexible License Manager status on (Mon|Tue|Wed|Thu|Fri|Sat|Sun) [0-9]{1,2}/[0-9]{1,2}/[0-9]{4} [0-9]{1,2}:[0-9]{2}',lines[1]), 'MISSING_STATUS_TIMESTAMP')
    require(lines[2]=='[Detecting lmgrd processes...]', 'UNKNOWN_SERVER_DISCOVERY_FORMAT')
    require(lines[3]=='License server status: '+ENDPOINT, 'WRONG_OR_MISSING_SERVER_ENDPOINT')
    server = re.escape(ENDPOINT.split('@')[1])
    require(match(r'License file[(]s[)] on '+server+r': .+:',lines[4]), 'UNREVIEWED_LICENSE_FILE_SOURCE')
    require(match(server+r': license server UP v[0-9]+(?:\.[0-9]+){1,3}',lines[5]), 'SERVER_NOT_CONFIRMED_UP')
    require(match(r'Vendor daemon status \(on [A-Za-z0-9_.-]+\):',lines[6]), 'MISSING_VENDOR_SECTION')
    require(match(r'ansyslmd: UP v[0-9]+(?:\.[0-9]+){1,3}',lines[7]), 'ANSYSLMD_NOT_CONFIRMED_UP')
    require(lines[8]=='Feature usage info:', 'MISSING_FEATURE_SECTION')
    usage=match(r'Users of ansys:  ?\(Total of (0|[1-9][0-9]*) (license|licenses) issued;  ?Total of (0|[1-9][0-9]*) (license|licenses) in use\)',lines[9])
    require(usage is not None, 'MISSING_OR_MALFORMED_ANSYS_USAGE')
    issued,in_use=int(usage[1]),int(usage[3])
    require(usage[2]==('license' if issued==1 else 'licenses') and usage[4]==('license' if in_use==1 else 'licenses'), 'COUNT_GRAMMAR_CONFLICT')
    require(0<=in_use<=issued, 'COUNT_RANGE_CONFLICT')
    if in_use==0:
        require(len(lines)==10, 'DUPLICATE_OR_UNKNOWN_ZERO_USAGE_TAIL')
    else:
        require(len(lines)>=14, 'TRUNCATED_CHECKOUT_DETAILS')
        require(match(r'"ansys" v[0-9]+(?:\.[0-9]+)+, vendor: ansyslmd, expiry: (?:[0-9]{1,2}-[A-Za-z]{3}-[0-9]{4}|permanent)',lines[10]), 'WRONG_OR_MISSING_FEATURE_DETAILS')
        require(match(r'vendor_string: [!-~]+',lines[11]), 'MISSING_VENDOR_STRING')
        require(lines[12]=='floating license', 'UNREVIEWED_LICENSE_TYPE')
        rows=lines[13:]
        for row in rows:
            require(match(r'[!-~]+ [!-~]+ [!-~]+ [1-9][0-9]* \(v[0-9]+(?:\.[0-9]+)+\) \('+re.escape('/'.join(ENDPOINT.split('@')[::-1]))+r' [0-9]+\), start (?:Mon|Tue|Wed|Thu|Fri|Sat|Sun) [0-9]{1,2}/[0-9]{1,2} [0-9]{1,2}:[0-9]{2}',row), 'UNKNOWN_OR_TRUNCATED_CHECKOUT_ROW')
        require(len(rows)==in_use and len(set(rows))==len(rows), 'SUMMARY_DETAIL_COUNT_CONFLICT')
    return {'issued':issued,'in_use':in_use,'available':issued-in_use}
