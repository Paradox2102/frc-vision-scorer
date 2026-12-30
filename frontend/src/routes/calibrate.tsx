import { createFileRoute } from "@tanstack/react-router";
import { useState } from "react";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import {
  Alert,
  Badge,
  Button,
  Modal,
  Loader,
  Select,
  Tabs,
} from "@mantine/core";
import {
  IconCamera,
  IconRefresh,
  IconMaximize,
  IconAdjustmentsHorizontal,
  IconVersions,
} from "@tabler/icons-react";
import { Workspace, useCalibration, cameraName } from "../Workspace";
import { api, type Competition } from "../model";
export const Route = createFileRoute("/calibrate")({
  component: Page,
  validateSearch: (s: Record<string, unknown>) => ({
    camera: s.camera ? String(s.camera) : undefined,
    match: s.match ? String(s.match) : undefined,
  }),
});
function Page() {
  return (
    <Workspace page="Calibration">
      {(event) => <Calibration event={event} />}
    </Workspace>
  );
}
type Version = {
  version_id: string;
  start_match?: string;
  label?: string;
  created_at: string;
  rms_error?: number;
  mode: string;
};
function Calibration({ event }: { event: Competition }) {
  const search = Route.useSearch(),
    key = event.event_key;
  const [tab, setTab] = useState<string | null>(
    search.match ? "Manual correction" : "Cameras",
  );
  const [camera, setCamera] = useState(search.camera || "main");
  const [zoom, setZoom] = useState(false);
  const [edit, setEdit] = useState(false);
  const [action, setAction] = useState<string>();
  const client = useQueryClient();
  const status = useCalibration(key);
  const cams = status.data?.cameras || {};
  const names = Array.from(
    new Set(["main", "corner_left", "corner_right", ...Object.keys(cams)]),
  );
  const cam = cams[camera],
    metrics = cam?.metrics;
  const params = new URLSearchParams({ event: key, camera });
  const preview =
    "/api/calibration/auto/preview?" +
    params +
    "&t=" +
    encodeURIComponent(cam?.created_at || "");
  const versions = useQuery({
    queryKey: ["versions", key, camera],
    queryFn: () =>
      api<{ versions: Version[] }>("/api/calibration/versions?" + params),
  });
  const layout = useQuery({
    queryKey: ["layout", key],
    queryFn: () =>
      api<{ record?: { status: string; frame_size: number[] } }>(
        "/api/calibration/layout?event=" + key,
      ),
  });
  const run = useMutation({
    mutationFn: (op: string) =>
      api("/api/calibration/auto/" + (op === "all" ? "run" : op), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          event: key,
          ...(op === "all" ? {} : { camera }),
          ...(op === "run" || op === "all" ? { force: true } : {}),
        }),
      }),
    onSuccess: () => {
      setAction(undefined);
      client.invalidateQueries({ queryKey: ["cameras", key] });
      client.invalidateQueries({ queryKey: ["versions", key] });
    },
  });
  const busy = run.isPending || status.data?.running;
  const selectedMatch = event.matches.find((m) => m.key === search.match)?.key;
  const tool =
    "/calibrate/classic?" +
    new URLSearchParams({
      studio: "manual",
      camera,
      ...(selectedMatch ? { match: selectedMatch } : {}),
    });
  const actions: Record<string, string> = {
    run: "Run calibration for " + cameraName(camera),
    all: "Run calibration for all cameras",
    confirm: "Save this calibration as a new version",
    accept: "Keep the existing calibration for this camera",
  };
  return (
    <>
      <div className="line heading">
        <div>
          <small>
            {event.event_name} · {key.slice(0, 4)}
          </small>
          <h1>Field calibration</h1>
        </div>
        <div className="buttons">
          <Button component="a" variant="default" href="/calibrate/classic">
            Classic editor
          </Button>
          <Button
            leftSection={<IconRefresh size={16} />}
            disabled={busy}
            onClick={() => setAction("all")}
          >
            Re-run all
          </Button>
        </div>
      </div>
      <Tabs
        value={tab}
        onChange={(v) => {
          setTab(v);
          if (v === "Cameras") {
            status.refetch();
            versions.refetch();
            layout.refetch();
          }
        }}
        keepMounted
      >
        <Tabs.List>
          {["Cameras", "Layout & match checks", "Manual correction"].map(
            (t) => (
              <Tabs.Tab value={t} key={t}>
                {t}
              </Tabs.Tab>
            ),
          )}
        </Tabs.List>
        <Tabs.Panel value="Cameras">
          {status.error && <Alert color="red">{status.error.message}</Alert>}
          <div className="camera-grid">
            {names.map((n) => (
              <button
                key={n}
                aria-pressed={n === camera}
                onClick={() => setCamera(n)}
              >
                <div className="line">
                  <b>
                    <IconCamera size={18} />
                    {cameraName(n)}
                  </b>
                  <Badge
                    color={cams[n]?.status === "confirmed" ? "teal" : "orange"}
                    variant="light"
                  >
                    {cams[n]?.status || "Unchecked"}
                  </Badge>
                </div>
                <small>
                  {cams[n]?.metrics?.n_tags ?? "—"} tags ·{" "}
                  {cams[n]?.metrics?.rms_px ?? "—"} px RMS
                </small>
              </button>
            ))}
          </div>
          <div className="ops-grid">
            <section className="board">
              <div className="line">
                <h2>{cameraName(camera)}</h2>
                {cam?.preview && (
                  <Button
                    variant="subtle"
                    size="xs"
                    onClick={() => setZoom(true)}
                    leftSection={<IconMaximize size={15} />}
                  >
                    Enlarge
                  </Button>
                )}
              </div>
              {status.isPending ? (
                <Loader />
              ) : cam?.preview ? (
                <button className="preview" onClick={() => setZoom(true)}>
                  <img
                    src={preview}
                    alt={cameraName(camera) + " tag overlay"}
                  />
                </button>
              ) : (
                <p>No saved overlay for this camera.</p>
              )}
              <small>
                {cam?.match_key || "No reference match"}{" "}
                {cam?.timestamp != null ? " · " + cam.timestamp + " s" : ""} ·{" "}
                {cam?.method?.replaceAll("_", " ")}
              </small>
              {metrics?.unused_visible_tags?.length ? (
                <Alert color="yellow" mt="md" title="Check the edges">
                  Tags {metrics.unused_visible_tags.join(", ")} were not
                  decoded. Check their orange labels against the field.
                </Alert>
              ) : null}
              {cam?.orientation?.status === "conflict" && (
                <Alert color="orange">
                  Conflicting orientation readings. Inspect the overlay.
                </Alert>
              )}
            </section>
            <div className="ops-stack">
              <section className="board">
                <h2>Calibration quality</h2>
                <div className="figures">
                  <div>
                    <small>Detected tags</small>
                    <strong>{metrics?.n_tags ?? "—"}</strong>
                  </div>
                  <div>
                    <small>RMS error</small>
                    <strong>{metrics?.rms_px ?? "—"} px</strong>
                  </div>
                  <div>
                    <small>Median field error</small>
                    <strong>
                      {metrics?.val_median_m != null
                        ? (metrics.val_median_m * 100).toFixed(1) + " cm"
                        : "—"}
                    </strong>
                  </div>
                  <div>
                    <small>Camera layout</small>
                    <strong>{layout.data?.record?.status || "Unknown"}</strong>
                  </div>
                </div>
                <p>{cam?.reason}</p>
                <div className="buttons">
                  {cam?.status === "ready" && (
                    <Button
                      disabled={busy}
                      onClick={() => setAction("confirm")}
                    >
                      Confirm
                    </Button>
                  )}
                  {cam?.epoch && ["failed", "ready"].includes(cam.status) && (
                    <Button
                      variant="default"
                      onClick={() => setAction("accept")}
                      disabled={busy}
                    >
                      Keep existing
                    </Button>
                  )}
                  <Button
                    onClick={() => setTab("Manual correction")}
                    leftSection={<IconAdjustmentsHorizontal />}
                  >
                    Correct manually
                  </Button>
                  <Button
                    variant="default"
                    onClick={() => setAction("run")}
                    disabled={busy}
                  >
                    Re-run
                  </Button>
                </div>
              </section>
              <section className="board">
                <h2>
                  <IconVersions size={17} /> Saved versions
                </h2>
                {versions.error ? (
                  <p>Cannot load versions.</p>
                ) : versions.data?.versions.length ? (
                  versions.data.versions.map((v) => (
                    <div className="version" key={v.version_id}>
                      <b>{v.label || v.mode}</b>
                      <small>
                        {v.start_match || "Event start"} ·{" "}
                        {v.created_at?.slice(0, 10)} ·{" "}
                        {v.rms_error?.toFixed(2) ?? "—"} px
                      </small>
                    </div>
                  ))
                ) : (
                  <p>No saved versions.</p>
                )}
              </section>
            </div>
          </div>
        </Tabs.Panel>
        <Tabs.Panel value="Layout & match checks">
          {(tab === "Layout & match checks" || edit) && (
            <iframe
              className="workbench"
              src="/calibrate/classic?studio=layout"
              title="Layout and per-match checks"
              onLoad={() => setEdit(true)}
            />
          )}
        </Tabs.Panel>
        <Tabs.Panel value="Manual correction">
          <Manual source={tool} visible={tab === "Manual correction"} />
        </Tabs.Panel>
      </Tabs>
      <Modal
        opened={zoom}
        onClose={() => setZoom(false)}
        size="95%"
        centered
        title={cameraName(camera)}
      >
        <img
          style={{ width: "100%" }}
          src={preview}
          alt="Enlarged calibration overlay"
        />
      </Modal>
      <Modal
        opened={!!action}
        onClose={() => setAction(undefined)}
        title="Calibration"
        centered
      >
        <p>
          {actions[action || ""]} for {event.event_name}?
        </p>
        {run.error && <Alert color="red">{run.error.message}</Alert>}
        <Button
          loading={run.isPending}
          onClick={() => action && run.mutate(action)}
        >
          Continue
        </Button>
      </Modal>
    </>
  );
}
function Manual({ source, visible }: { source: string; visible: boolean }) {
  const [loaded, setLoaded] = useState(false);
  return visible || loaded ? (
    <iframe
      className="workbench"
      title="Manual camera calibration"
      src={source}
      onLoad={() => setLoaded(true)}
    />
  ) : null;
}
