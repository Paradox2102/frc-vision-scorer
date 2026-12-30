import { CloudAccounts } from "./CloudAccounts";
import { CloudHistory } from "./Cloud";
import { useState, useEffect, type ReactNode } from "react";
import { useQuery } from "@tanstack/react-query";
import { Loader, Alert, Button } from "@mantine/core";
import { TopBar, useSidebar } from "./TopBar";
import { EventPicker } from "./EventPicker";
import { api, type Competition } from "./model";
export function Workspace({
  page,
  children,
}: {
  page: "Calibration" | "Scorer" | "Admin";
  children: (e: Competition) => ReactNode;
}) {
  const [open, setOpen] = useState(false);
  const [collapsed, collapse] = useSidebar();
  const current = useQuery({
    queryKey: ["event"],
    queryFn: async () => {
      const r = await fetch("/api/event/current");
      if (r.status === 404) {
        // After a server restart the selected event is in memory only.
        // A persisted watch must still expose its stop button.
        if (page === "Admin") {
          const watch = await api<{ enabled: boolean; event: string }>(
            "/api/cloud/watch",
          );
          if (watch.enabled)
            return {
              event_key: watch.event,
              event_name: watch.event,
              matches: [],
              teams: {},
            };
        }
        return null;
      }
      if (!r.ok) throw Error("Could not load event");
      return (await r.json()) as Competition;
    },
  });
  const event = current.data;
  useEffect(() => {
    document.title = "Parallax · " + page;
  }, [page]);
  return (
    <>
      <TopBar
        page={page}
        collapsed={collapsed}
        collapse={collapse}
        onEvent={() => setOpen(true)}
        event={event && event.event_name + " · " + event.event_key.slice(0, 4)}
      />
      <EventPicker
        opened={open}
        onClose={() => setOpen(false)}
        eventKey={event?.event_key}
        onLoaded={() => location.assign(location.pathname)}
      />
      <main className="ops">
        {current.isPending ? (
          <Loader />
        ) : current.error ? (
          <Alert color="red">{current.error.message}</Alert>
        ) : event ? (
          <div key={event.event_key}>{children(event)}</div>
        ) : (
          <>
            {page === "Scorer" && location.hash === "#cloud" && (
              <CloudHistory />
            )}
            <section className="empty">
              <h2>{page}</h2>
              <p>Select an event to get started.</p>
              <Button onClick={() => setOpen(true)}>Choose event</Button>{" "}
              {page === "Admin" && <CloudAccounts />}
              {page !== "Admin" && (
                <Button
                  component="a"
                  variant="default"
                  href={location.pathname + "/classic"}
                >
                  Open classic tools
                </Button>
              )}
            </section>
          </>
        )}
      </main>
    </>
  );
}
export type Camera = {
  status: string;
  preview?: string;
  created_at?: string;
  reason?: string;
  epoch?: string;
  orientation?: { status: string };
  metrics?: {
    n_tags?: number;
    rms_px?: number;
    val_median_m?: number;
    unused_visible_tags?: number[];
  };
  match_key?: string;
  timestamp?: number;
  method?: string;
};
export type Calibration = {
  running: boolean;
  cameras: Record<string, Camera>;
  watch_ready?: boolean;
};
export function useCalibration(key: string) {
  return useQuery({
    queryKey: ["cameras", key],
    queryFn: () =>
      api<Calibration>(
        "/api/calibration/auto/status?event=" + encodeURIComponent(key),
      ),
    refetchInterval: (q) => (q.state.data?.running ? 3000 : 15000),
  });
}
export function cameraName(key: string) {
  return (
    (
      {
        main: "Main camera",
        corner_left: "Left corner",
        corner_right: "Right corner",
      } as Record<string, string>
    )[key] || key.replaceAll("_", " ")
  );
}
