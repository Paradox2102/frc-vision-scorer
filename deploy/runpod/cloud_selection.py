"""Soft geography for new approvals. Old quotes remain pinned to one exact offer."""

import math
import re

# Approximate proximity, not measured network latency. Unknown locations are
# still eligible if there is no better match. Within each tier choose by price.
WEST, CENTRAL, EAST = "US West", "US Central", "US East"
CA, EU, ASIA, AU, SA, ME, AF = (
    "Canada",
    "Europe",
    "Asia",
    "Oceania",
    "South America",
    "Middle East",
    "Africa",
)
ANY = "Anywhere"
NEARBY = {
    WEST: (CENTRAL, CA, EAST),
    CENTRAL: (WEST, EAST, CA),
    EAST: (CENTRAL, CA, WEST, EU),
    CA: (EAST, CENTRAL, WEST),
    EU: (ME, AF, EAST),
    ASIA: (AU, ME, WEST),
    AU: (ASIA, WEST),
    SA: (EAST, CENTRAL, WEST),
    ME: (EU, ASIA, AF),
    AF: (ME, EU),
    ANY: (),
}

# Vast supplies state names, RunPod data center codes and Lambda zone names.
STATES = {
    WEST: "West,AK,Alaska,AZ,Arizona,CA,California,CO,Colorado,HI,Hawaii,ID,Idaho,MT,Montana,NV,Nevada,NM,New Mexico,OR,Oregon,UT,Utah,WA,Washington,WY,Wyoming",
    CENTRAL: "Central,South,AR,Arkansas,IA,Iowa,IL,Illinois,IN,Indiana,KS,Kansas,LA,Louisiana,MN,Minnesota,MO,Missouri,MS,Mississippi,ND,North Dakota,NE,Nebraska,OK,Oklahoma,SD,South Dakota,TX,Texas,WI,Wisconsin",
    EAST: "East,AL,Alabama,CT,Connecticut,DC,District of Columbia,DE,Delaware,FL,Florida,GA,Georgia,KY,Kentucky,MA,Massachusetts,MD,Maryland,ME,Maine,MI,Michigan,NC,North Carolina,NH,New Hampshire,NJ,New Jersey,NY,New York,OH,Ohio,PA,Pennsylvania,RI,Rhode Island,SC,South Carolina,TN,Tennessee,VA,Virginia,VT,Vermont,WV,West Virginia",
}
US = {
    state.upper(): zone for zone, names in STATES.items() for state in names.split(",")
}
COUNTRIES = {
    CA: "CA CANADA",
    EU: "EU EUR EUROPE AD AL AT BE BG BY CH CY CZ DE DK EE ES FI FR GB GR HR HU IE IS IT LT LU LV MD MK MT NL NO PL PT RO RS RU SE SI SK UA UK",
    ASIA: "AP APAC BD CN HK ID IN JP KH KR KZ LK MN MY NP PH PK SG TH TW VN",
    AU: "AU NZ",
    SA: "AR BO BR CL CO EC PE PY UY VE",
    ME: "AE BH IL IQ JO KW OM QA SA TR",
    AF: "DZ EG GH KE MA NG TN ZA",
}
COUNTRY = {code: zone for zone, codes in COUNTRIES.items() for code in codes.split()}


def area(region):
    name = region.upper().strip()
    if "," in name:
        place, country = (part.strip() for part in name.rsplit(",", 1))
        if country in ("US", "USA", "UNITED STATES"):
            return US.get(place.split(",")[-1].strip(), "Other")
        return COUNTRY.get(country, "Other")
    prefix, _, rest = name.partition("-")
    if prefix == "US":
        return US.get(rest.split("-")[0], "Other")
    if re.fullmatch(r"IN\d+", name):
        return ASIA
    return COUNTRY.get(prefix, "Other")


def ranked(rows, preferred):
    zones = () if preferred == ANY else (preferred, *NEARBY[preferred])

    def order(row):
        zone = area(row["region"])
        priority = zones.index(zone) if zone in zones else len(zones)
        if zones and zone == "Other":
            priority += 1
        return (
            priority,
            row["rate"],
            row.get("download_per_gb", 0) + row.get("upload_per_gb", 0),
            row["region"],
        )

    return sorted(rows, key=order)


def quote(offer):
    return {k: v for k, v in offer.items() if k not in ("available", "area")}


PRICES = ("rate", "download_per_gb", "upload_per_gb")


def matching(rows, approval):
    """Only geography and prices may vary. Pin SKU, memory, billing, VM type, etc."""
    if approval.get("flexible") is not True:
        return [row for row in rows if quote(row) == quote(approval)]
    preferred = approval.get("region")
    if not isinstance(preferred, str) or preferred not in NEARBY:
        return []
    caps = {k: approval[k] for k in PRICES if k in approval}
    if any(type(n) not in (int, float) or not 0 <= n < math.inf for n in caps.values()):
        return []
    if not caps.get("rate"):
        return []
    target = quote(approval)
    del target["flexible"]
    matches = []
    for row in rows:
        if row.get("available", 1) <= 0 or not 0 < row["rate"] <= caps["rate"]:
            continue
        # Missing transfer caps must not implicitly authorize a metered offer.
        if any(
            (k in row) != (k in caps) or row.get(k, 0) > caps.get(k, 0) for k in PRICES
        ):
            continue
        if dict(quote(row), region=preferred, **caps) == target:
            matches.append(row)
    return ranked(matches, preferred)


def approved_offer(rows, requested):
    matches = matching(rows, requested)
    if not matches:
        return None
    selected = quote(matches[0])
    if requested.get("flexible") is True:
        selected.update(flexible=True, region=requested["region"])
        for field in PRICES:
            if field in selected:
                selected[field] = requested[field]
    return selected


def resolve(rows, reserved, approval, update):
    """Keep the slot reserved at dispatch if possible. Recheck before the paid call."""
    choices = matching(rows, approval or reserved)
    if not choices:
        raise ValueError("Offer expired")
    if any(quote(row) == reserved for row in choices):
        return reserved
    selected = quote(choices[0])
    update(offer=selected)
    return selected
