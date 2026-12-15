#!/usr/bin/env python3
"""PreToolUse hook: WebFetch may only reach the public internet.

The CLI runs inside ai.Bix's container, next to the app's internal routes, the
other containers and the LAN. WebFetch does connect to those addresses (it has
only failed so far because it forces HTTPS), and a web page can ask the model to
try. So a fetch goes ahead only if every address its host resolves to is public.

Exit 0 lets the fetch go ahead; exit 2 blocks it, and stderr tells the model why.
The CLI treats any other exit code, and a timeout, as "go ahead", so everything
unexpected ends in exit 2, and the lookup is given up well before the timeout in
hooks.json.

Known limit: the CLI resolves the name again when it connects. A host that answers
with a public address here and a private one a moment later (DNS rebinding) gets
past this. Closing that needs a filter on the connection itself.
"""
import ipaddress
import json
import os
import re
import socket
import sys
import threading
from urllib.parse import urlsplit

RESOLVE_TIMEOUT_S = 10
# Anything else (backslashes, "user@", percent-encoding, full-width digits) can mean one
# host to this parser and another to the CLI's.
PLAIN_HOST = re.compile(r"[A-Za-z0-9._-]+|\[[0-9A-Fa-f:.]+\]")


class Blocked(Exception):
    pass


def host_of(url: object) -> str:
    if not isinstance(url, str):
        raise Blocked("the request has no URL")
    match = re.match(r"https?://([^/?#]*)", url, re.IGNORECASE)
    if match is None:
        raise Blocked("only http and https URLs can be fetched")
    host = re.sub(r":\d*$", "", match[1])
    if not PLAIN_HOST.fullmatch(host):
        raise Blocked("the URL's host isn't a plain hostname or address")
    if urlsplit(url).hostname != host.strip("[]").lower():
        raise Blocked("the URL's host is ambiguous")
    return host.strip("[]")


def resolve(host: str) -> list[str]:
    """Every address for the host. getaddrinfo has no timeout of its own, hence the thread."""
    found: list[str] = []
    failed: list[OSError | UnicodeError] = []

    def look_up() -> None:
        try:
            found.extend(str(info[4][0]) for info in
                         socket.getaddrinfo(host, None, type=socket.SOCK_STREAM))
        except (OSError, UnicodeError) as e:
            failed.append(e)
    worker = threading.Thread(target=look_up, daemon=True)
    worker.start()
    worker.join(RESOLVE_TIMEOUT_S)
    if worker.is_alive():
        raise Blocked(f"looking up {host} took too long")
    if failed or not found:
        raise Blocked(f"{host} can't be found ({failed[0] if failed else 'no addresses'})")
    return found


def is_public(address: str) -> bool:
    ip = ipaddress.ip_address(address.partition("%")[0])
    if isinstance(ip, ipaddress.IPv6Address):
        # IPv6 forms that carry an IPv4 address are only as public as that address.
        inner = ip.ipv4_mapped or ip.sixtofour or (ip.teredo[1] if ip.teredo else None)
        if inner is None and ip in ipaddress.ip_network("64:ff9b::/96"):
            inner = ipaddress.ip_address(int(ip) & 0xFFFFFFFF)
        if inner is not None:
            return inner.is_global and not inner.is_multicast
    return ip.is_global and not ip.is_multicast


def check(url: object) -> None:
    host = host_of(url)
    private = [a for a in resolve(host) if not is_public(a)]
    if private:
        raise Blocked(f"{host} is a private or local address ({private[0]})")


def main() -> int:
    try:
        check(json.load(sys.stdin)["tool_input"].get("url"))
    except Blocked as e:
        print(f"Blocked by ai.Bix: {e}. Only public web pages can be fetched here. "
              "Don't retry or look for another way in; tell the user.", file=sys.stderr)
        return 2
    except Exception as e:   # fail closed: any other exit code would let the fetch go ahead
        print(f"Blocked by ai.Bix: the address check failed ({type(e).__name__}: {e}).",
              file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    code = main()
    sys.stderr.flush()
    os._exit(code)   # a lookup thread that is still stuck must not hold the exit up
