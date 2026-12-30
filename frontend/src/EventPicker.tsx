import { useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Alert,
  Button,
  Group,
  Loader,
  Modal,
  Paper,
  SegmentedControl,
  Select,
  Stack,
  Text,
  TextInput,
} from "@mantine/core";
import { IconCalendar, IconSearch } from "@tabler/icons-react";
import { api, type Competition } from "./model";

type Props = {
  opened: boolean;
  onClose: () => void;
  eventKey?: string;
  onLoaded?: (eventKey: string) => void;
  required?: boolean;
};

type Listing = {
  event_key: string;
  event_name: string;
  location?: string;
  start_date?: string | null;
  end_date?: string | null;
  n_matches?: number;
};

const latestYear = new Date().getFullYear() + 1;
const years = Array.from({ length: latestYear - 1992 + 1 }, (_, i) =>
  String(latestYear - i),
);
const dateFormat = new Intl.DateTimeFormat("en-US", {
  month: "short",
  day: "numeric",
  timeZone: "UTC",
});
function details(item: Listing) {
  const start = item.start_date && new Date(item.start_date);
  const end = item.end_date && new Date(item.end_date);
  const dates =
    start && Number.isFinite(start.valueOf())
      ? end && Number.isFinite(end.valueOf()) && end >= start
        ? dateFormat.formatRange(start, end)
        : dateFormat.format(start)
      : null;
  const count = item.n_matches;
  return [
    dates,
    item.location,
    count != null
      ? `${count} processed ${count === 1 ? "match" : "matches"}`
      : null,
  ]
    .filter(Boolean)
    .join(" · ");
}

export function EventPicker(props: Props) {
  // Remount on each open so a previous search or failed load cannot leak through.
  return props.opened ? <PickerDialog {...props} /> : null;
}

function PickerDialog({
  eventKey,
  onClose,
  onLoaded,
  required = false,
}: Props) {
  const cache = useQueryClient();
  const [source, setSource] = useState("Blue Alliance");
  const [year, setYear] = useState(
    years.find((y) => eventKey?.startsWith(y)) ?? String(latestYear - 1),
  );
  const [choice, setChoice] = useState<string | null>(null);
  const [manual, setManual] = useState("");
  const directory = useQuery({
    queryKey: ["tba-events", year],
    queryFn: ({ signal }) =>
      api<Listing[]>("/api/scouting/events/" + year, { signal }),
    staleTime: 5 * 60 * 1000,
    enabled: source === "Blue Alliance",
    retry: false,
  });
  const saved = useQuery({
    queryKey: ["events"],
    queryFn: () => api<Listing[]>("/api/scouting/events"),
    enabled: source === "Saved",
  });
  const active = useQuery({
    queryKey: ["job"],
    queryFn: () => api<{ job_id: string | null }>("/api/job/active"),
    refetchInterval: 5000,
  });
  const load = useMutation({
    mutationFn: async (url: string) => {
      const check = await api<{ job_id: string | null }>("/api/job/active");
      if (check.job_id)
        throw Error("Finish the current analysis before switching events.");
      return api<Competition>("/api/event/load", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url }),
      });
    },
    onSuccess: async (event) => {
      cache.setQueryData(["event"], event);
      await Promise.all(
        [["event"], ["events"], ["saved", event.event_key]].map((queryKey) =>
          cache.invalidateQueries({ queryKey }),
        ),
      );
      onLoaded?.(event.event_key);
      onClose();
    },
  });
  const list = source === "Saved" ? saved : directory;
  const { options, byKey } = useMemo(() => {
    const byKey = new Map((list.data ?? []).map((e) => [e.event_key, e]));
    const options = [...byKey.values()].map((e) => ({
      value: e.event_key,
      label: [e.event_name, e.event_key, e.location]
        .filter(Boolean)
        .join(" · "),
    }));
    return { options, byKey };
  }, [list.data]);
  const selected = choice ? byKey.get(choice) : undefined;
  const input = source === "Manual" ? manual.trim() : selected?.event_key;
  const locked = required || load.isPending;
  return (
    <Modal
      opened
      styles={{
        header: {
          color: "var(--ink)",
          height: "auto",
          gap: "8px",
          flexWrap: "nowrap",
        },
      }}
      title={
        <Text span fw={700} size="lg">
          Choose event
        </Text>
      }
      centered
      size="lg"
      onClose={() => {
        if (!locked) onClose();
      }}
      withCloseButton={!locked}
      closeOnEscape={!locked}
      closeOnClickOutside={!locked}
    >
      <Stack gap="md">
        <SegmentedControl
          fullWidth
          size="sm"
          data={["Blue Alliance", "Saved", "Manual"]}
          value={source}
          disabled={load.isPending}
          onChange={(v) => {
            setSource(v);
            setChoice(null);
            load.reset();
          }}
        />
        {source === "Blue Alliance" && (
          <Select
            label="Competition year"
            data={years}
            searchable
            allowDeselect={false}
            leftSection={<IconCalendar size={17} />}
            value={year}
            disabled={load.isPending}
            onChange={(v) => {
              if (v && v !== year) {
                setChoice(null);
                setYear(v);
                load.reset();
              }
            }}
          />
        )}
        {source === "Manual" ? (
          <TextInput
            label="Blue Alliance URL or event key"
            placeholder="2026cur"
            value={manual}
            description="Local fixture keys also work."
            disabled={load.isPending}
            onChange={(e) => {
              setManual(e.currentTarget.value);
              load.reset();
            }}
          />
        ) : list.error ? (
          <Alert color="orange">
            {list.error.message}{" "}
            <Button
              size="compact-xs"
              variant="subtle"
              onClick={() => list.refetch()}
            >
              Retry
            </Button>
          </Alert>
        ) : (
          <Select
            key={source + year}
            label={
              source === "Saved" ? "Events with processed matches" : "Event"
            }
            searchable
            clearable
            data={options}
            value={choice}
            onChange={(v) => {
              setChoice(v);
              load.reset();
            }}
            disabled={list.isPending || load.isPending}
            leftSection={
              list.isPending ? <Loader size="xs" /> : <IconSearch size={17} />
            }
            placeholder={
              list.isPending
                ? "Loading events…"
                : "Search by name, location or event key"
            }
            nothingFoundMessage={
              options.length ? "No matching events" : "No events available"
            }
            renderOption={({ option }) => {
              const item = byKey.get(option.value);
              if (!item) return option.label;
              return (
                <div>
                  <Text size="sm" fw={600}>
                    {item.event_name}
                  </Text>
                  <Text size="xs" c="dimmed">
                    {[item.event_key, details(item)]
                      .filter(Boolean)
                      .join(" · ")}
                  </Text>
                </div>
              );
            }}
            description={
              list.isPending
                ? undefined
                : `${options.length} ${options.length === 1 ? "event" : "events"} available`
            }
          />
        )}
        {selected && source !== "Manual" && (
          <Paper withBorder p="md" radius="md">
            <Text size="sm" fw={650}>
              {selected.event_name} · {selected.event_key}
            </Text>
            <Text size="sm" c="dimmed">
              {details(selected)}
            </Text>
          </Paper>
        )}
        {active.data?.job_id && (
          <Alert color="orange">
            Finish the current analysis before switching events.
          </Alert>
        )}
        {load.error && <Alert color="red">{load.error.message}</Alert>}
        <Group justify="flex-end">
          {!required && (
            <Button
              variant="default"
              disabled={load.isPending}
              onClick={onClose}
            >
              Cancel
            </Button>
          )}
          <Button
            loading={load.isPending}
            disabled={!input || !!active.data?.job_id}
            onClick={() => {
              if (input) load.mutate(input);
            }}
          >
            Load event
          </Button>
        </Group>
      </Stack>
    </Modal>
  );
}
