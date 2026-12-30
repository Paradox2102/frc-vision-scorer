import { NumberInput, Select, SimpleGrid, Stack, Text } from "@mantine/core";
import { useState } from "react";
import { providers } from "./CloudAccounts";

export type Offer = {
  provider: string;
  gpu: string;
  sku?: string;
  region: string;
  spot: boolean;
  rate: number;
  download_per_gb?: number;
  upload_per_gb?: number;
  currency: string;
  vram: number;
  workload_type?: string;
  area?: string;
  available?: number;
  flexible?: boolean;
};

export const price = (o: Offer, n = o.rate) =>
  new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: o.currency,
    maximumFractionDigits: o.provider === "Vast.ai" ? 6 : 3,
  }).format(n);

export const tier = (o: Offer) =>
  o.gpu +
  " · " +
  (o.spot ? "Spot" : "On demand") +
  " · " +
  o.region +
  (o.flexible && o.region !== "Anywhere" ? " preferred" : "");

const regions = [
  "Anywhere",
  "US West",
  "US Central",
  "US East",
  "Canada",
  "Europe",
  "Asia",
  "Oceania",
  "South America",
  "Middle East",
  "Africa",
];
const storageKey = "parallax.gpuRegion";

function initialRegion() {
  try {
    const saved = localStorage.getItem(storageKey);
    if (saved && regions.includes(saved)) return saved;
  } catch {
    /* Private browsing can disable storage. */
  }
  const zone = Intl.DateTimeFormat().resolvedOptions().timeZone;
  if (/^America\/(Los_Angeles|Denver|Phoenix|Boise|Anchorage)/.test(zone))
    return "US West";
  if (/^America\/(Chicago|Indiana\/Knox|Menominee|North_Dakota)/.test(zone))
    return "US Central";
  if (/^America\/(New_York|Detroit|Indiana|Kentucky)/.test(zone))
    return "US East";
  if (
    /^America\/(Vancouver|Toronto|Edmonton|Winnipeg|Halifax|Montreal)/.test(
      zone,
    )
  )
    return "Canada";
  if (/^America\/(Sao_Paulo|Bogota|Argentina|Santiago|Lima)/.test(zone))
    return "South America";
  if (/^Asia\/(Dubai|Riyadh|Jerusalem|Beirut|Qatar)/.test(zone))
    return "Middle East";
  if (/^(Australia|Pacific)\//.test(zone)) return "Oceania";
  const continent = zone.split("/")[0];
  return regions.includes(continent) ? continent : "Anywhere";
}

export function useRegion() {
  const [preferred, set] = useState(initialRegion);
  return {
    preferred,
    chooseRegion(value: string) {
      set(value);
      try {
        localStorage.setItem(storageKey, value);
      } catch {
        /* Keep the choice in memory. */
      }
    },
  };
}

// Some providers return repeating decimal prices. Never round the displayed
// ceiling below a matching quote or silently charge more than the shown limit.
function ceiling(n: number, scale = 1000) {
  const nearest = Math.round(n * scale);
  return (nearest / scale >= n ? nearest : nearest + 1) / scale;
}

function groupModels(offers: Offer[]) {
  // The server ranks live locations. Preserve that ordering within each model.
  const groups = new Map<string, Offer[]>();
  for (const o of offers) {
    const key = JSON.stringify([
      o.provider,
      o.gpu,
      o.sku,
      o.vram,
      o.currency,
      o.spot,
      o.workload_type,
    ]);
    const rows = groups.get(key) ?? [];
    rows.push(o);
    groups.set(key, rows);
  }
  return Array.from(groups, ([value, rows]) => {
    const first = rows[0];
    const rates = rows.map((o) => ceiling(o.rate));
    const low = Math.min(...rates);
    const high = Math.max(...rates);
    const range =
      price(first, low) +
      (low === high ? "" : "–" + price(first, high)) +
      "/hr";
    const label = [
      first.gpu,
      first.vram + " GB",
      first.spot ? "Spot" : "",
      range,
    ]
      .filter(Boolean)
      .join(" · ");
    return { value, label, rows, low, high, range };
  }).sort((a, b) => a.low - b.low || a.label.localeCompare(b.label));
}

function approval(rows: Offer[], preferred: string, rate: number): Offer {
  const best = rows[0];
  // Older scorers only support a pinned quote.
  if (!best.area) return best;
  const result = { ...best, flexible: true, region: preferred, rate };
  delete result.available;
  delete result.area;
  for (const field of ["download_per_gb", "upload_per_gb"] as const) {
    if (best[field] !== undefined)
      result[field] = ceiling(
        Math.max(...rows.map((o) => o[field] ?? 0)),
        1_000_000,
      );
  }
  return result;
}

export function useGpuPicker(
  offers: Offer[],
  region: ReturnType<typeof useRegion>,
  auto = false,
) {
  const [selected, setSelected] = useState<string | null>(null);
  const [limit, setLimit] = useState<number | string | null>(null);
  const groups = groupModels(offers);
  const model = selected
    ? groups.find((g) => g.value === selected)
    : auto
      ? groups[0]
      : undefined;
  const max = limit ?? (model ? ceiling(model.rows[0].rate) : "");
  const valid =
    model && typeof max === "number" && max >= model.low && max <= model.high;
  const eligible = valid ? model.rows.filter((o) => o.rate <= max) : [];
  const best = eligible[0];
  const offer = best
    ? approval(eligible, region.preferred, Number(max))
    : undefined;
  function select(value: string | null) {
    setSelected(value);
    setLimit(null);
  }
  const locations = new Set(eligible.map((o) => o.region)).size;
  return {
    groups,
    model,
    best,
    offer,
    max,
    setLimit,
    select,
    locations,
    ...region,
  };
}

type Picker = ReturnType<typeof useGpuPicker>;

export function ProviderSelect({
  value,
  onChange,
  picker,
}: {
  value: string;
  onChange: (name: string) => void;
  picker: Picker;
}) {
  return (
    <SimpleGrid cols={2} spacing="sm">
      <Select
        label="Provider"
        data={providers}
        value={value}
        allowDeselect={false}
        onChange={(v) => v && onChange(v)}
      />
      <Select
        label="Preferred region"
        data={regions}
        value={picker.preferred}
        allowDeselect={false}
        onChange={(v) => {
          if (!v) return;
          picker.chooseRegion(v);
        }}
      />
    </SimpleGrid>
  );
}

export function GpuPicker({
  picker,
  onChange,
}: {
  picker: Picker;
  onChange?: () => void;
}) {
  const { groups, model, best, preferred, max, setLimit } = picker;
  const worldwide = preferred === "Anywhere";
  const fallback = !worldwide && best && best.area !== preferred;
  return (
    <Stack gap="xs">
      <Select
        label="GPU model"
        placeholder="Choose an available GPU"
        searchable
        allowDeselect={false}
        data={groups.map(({ value, label }) => ({ value, label }))}
        value={model?.value ?? null}
        onChange={(v) => {
          picker.select(v);
          onChange?.();
        }}
        nothingFoundMessage="No matching GPU model"
      />
      {model && model.rows[0].area && (
        <div className="gpu-price">
          <div>
            <Text fw={600} size="sm">
              {model.range} worldwide
            </Text>
            {best && (
              <Text size="sm">
                {fallback ? "Fallback" : "Best match"} · {best.region} ·{" "}
                {price(best, ceiling(best.rate))}/hr
              </Text>
            )}
            <Text size="xs" c="dimmed">
              {best &&
                picker.locations > 1 &&
                picker.locations + " locations within limit. "}
              {worldwide
                ? "Lowest hourly price first."
                : fallback
                  ? "No match in " +
                    preferred +
                    " within your limit. Other regions are eligible."
                  : "Nearby regions first, then other regions within your limit."}
            </Text>
          </div>
          {model.low !== model.high && (
            <NumberInput
              label={"Max / hour (" + model.rows[0].currency + ")"}
              decimalScale={3}
              hideControls
              allowNegative={false}
              clampBehavior="none"
              min={model.low}
              max={model.high}
              value={max}
              onChange={setLimit}
              error={!best && "Use a price in this range."}
            />
          )}
        </div>
      )}
    </Stack>
  );
}
