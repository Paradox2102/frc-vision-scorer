import { useEffect, useRef, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Alert,
  Anchor,
  Button,
  Divider,
  Group,
  Loader,
  Modal,
  Paper,
  SimpleGrid,
  Stack,
  Text,
  TextInput,
} from "@mantine/core";
import { IconExternalLink, IconKey } from "@tabler/icons-react";

const portals: Record<string, string> = {
  "Jarvis Labs": "https://jarvislabs.ai/settings/api-keys",
  "Lambda Cloud": "https://cloud.lambda.com/api-keys",
  "Vast.ai": "https://console.vast.ai/manage-keys/",
  RunPod: "https://console.runpod.io/user/credentials",
};
export const providers = Object.keys(portals);
const url = "/api/cloud/accounts";
type Account = {
  slug: string;
  provider: string;
  variable: string;
  source: string;
  saved: boolean;
  cli?: boolean;
  guard?: string;
};
type Accounts = { accounts: Account[]; preview: boolean };
type Action = "save" | "remove" | "check";

function useAccounts(enabled: boolean) {
  return useQuery({
    queryKey: ["cloud-accounts"],
    queryFn: async (): Promise<Accounts> => {
      const r = await fetch(url, { cache: "no-store" });
      if (!r.ok)
        throw Error(
          "Open Studio on the scorer and check its private file permissions.",
        );
      return r.json();
    },
    enabled,
    refetchOnWindowFocus: false,
    retry: false,
  });
}

// Start with the first saved account. Never switch providers underneath
// a selection, an open confirmation or an in-flight approval.
export function useGpuProvider() {
  const accounts = useAccounts(true);
  const [choice, choose] = useState<string | null>(null);
  const saved = accounts.data?.accounts?.filter((a) => a.saved) ?? [];
  const provider = choice ?? saved[0]?.provider ?? providers[0];
  useEffect(() => {
    if (!accounts.isPending && !choice) choose(provider);
  }, [accounts.isPending, choice, provider]);
  return {
    provider,
    setProvider: choose,
    ready: !!choice || !accounts.isPending,
  };
}

export function CloudAccounts({
  provider = providers[0],
  compact = false,
}: {
  provider?: string;
  compact?: boolean;
}) {
  const [open, setOpen] = useState(false);
  const [choice, setChoice] = useState(provider);
  const [busy, setBusy] = useState<Action | null>(null);
  const settings = useAccounts(open);
  const selected = settings.data?.accounts.find((a) => a.provider === choice);
  return (
    <>
      <Button
        variant={compact ? "subtle" : "default"}
        size={compact ? "compact-xs" : "sm"}
        leftSection={<IconKey size={16} />}
        onClick={() => {
          setChoice(provider);
          setOpen(true);
        }}
      >
        GPU accounts
      </Button>
      <Modal
        stackId="accounts"
        title={
          <Text fw={700} size="lg">
            GPU accounts
          </Text>
        }
        opened={open}
        onClose={() => {
          if (!busy) setOpen(false);
        }}
        withCloseButton={!busy}
        size="lg"
        centered
      >
        <Stack gap="md">
          <Text size="sm" c="dimmed">
            Save a key on this scorer, then check read access. Neither step
            rents a GPU.
          </Text>
          {settings.error ? (
            <Alert color="red">{settings.error.message}</Alert>
          ) : !settings.data ? (
            <Loader />
          ) : (
            <>
              <SimpleGrid cols={2} spacing="xs">
                {settings.data.accounts.map((a) => (
                  <Paper
                    key={a.slug}
                    component="button"
                    type="button"
                    withBorder
                    p="sm"
                    radius="md"
                    ta="left"
                    aria-pressed={a.provider === choice}
                    disabled={!!busy}
                    style={{
                      cursor: "pointer",
                      ...(a.provider === choice && {
                        borderColor: "var(--mantine-primary-color-filled)",
                        background: "var(--mantine-primary-color-light)",
                      }),
                    }}
                    onClick={() => setChoice(a.provider)}
                  >
                    <Text size="sm" fw={650}>
                      {a.provider}
                    </Text>
                    <Text size="xs" c="dimmed">
                      {a.source || (a.cli ? "Check CLI login" : "No key set")}
                    </Text>
                  </Paper>
                ))}
              </SimpleGrid>
              {selected && open && (
                <AccountForm
                  key={selected.slug}
                  account={selected}
                  busy={busy}
                  setBusy={setBusy}
                />
              )}
              {settings.data.preview && (
                <Alert color="blue" variant="light">
                  Replay preview. Keys are saved for this checkout. Rentals are
                  disabled here.
                </Alert>
              )}
            </>
          )}
        </Stack>
      </Modal>
    </>
  );
}

function AccountForm({
  account: a,
  busy,
  setBusy,
}: {
  account: Account;
  busy: Action | null;
  setBusy: (action: Action | null) => void;
}) {
  const client = useQueryClient();
  const input = useRef<HTMLInputElement>(null);
  const [typed, setTyped] = useState(false);
  const [removing, setRemoving] = useState(false);
  const [notice, setNotice] = useState<{
    error?: boolean;
    message: string;
  } | null>(null);
  async function send(action: Action) {
    if (busy || !input.current) return;
    // Keep secrets out of React state, query caches, URLs and mutation history.
    const body = JSON.stringify(
      action === "save"
        ? { action, key: input.current.value.trim() }
        : { action },
    );
    input.current.value = "";
    setTyped(false);
    setBusy(action);
    setRemoving(false);
    setNotice(null);
    try {
      const response = await fetch(url + "/" + a.slug, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body,
        cache: "no-store",
        redirect: "error",
      });
      if (!response.ok) {
        const detail = (await response.json()).detail;
        setNotice({
          error: true,
          message:
            typeof detail === "string" ? detail : "Account request failed.",
        });
        return;
      }
      if (action !== "check") {
        await client.invalidateQueries({ queryKey: ["cloud-accounts"] });
        void client.invalidateQueries({ queryKey: ["gpu-rates", a.provider] });
      }
      setNotice({
        message:
          action === "save"
            ? "Key saved. Check access to verify it."
            : action === "remove"
              ? "Saved key removed. Existing local credentials still apply."
              : "Read access confirmed. Rental permissions are checked by the provider at launch.",
      });
    } catch {
      setNotice({
        error: true,
        message: "Could not confirm the result. Reopen GPU accounts to check.",
      });
    } finally {
      setBusy(null);
    }
  }
  return (
    <Stack gap="sm">
      <Divider />
      <Group justify="space-between" gap="xs">
        <Text size="sm" fw={600}>
          {a.provider}
        </Text>
        <Anchor
          href={portals[a.provider]}
          target="_blank"
          rel="noreferrer"
          size="sm"
        >
          Get an API key{" "}
          <IconExternalLink size={14} style={{ verticalAlign: "middle" }} />
        </Anchor>
      </Group>
      <TextInput
        label="API key"
        type="password"
        autoComplete="new-password"
        spellCheck={false}
        ref={input}
        maxLength={4096}
        disabled={!!busy || removing}
        placeholder={a.saved ? "Paste a replacement key" : "Paste your API key"}
        onChange={(e) => {
          setTyped(!!e.currentTarget.value.trim());
          setNotice(null);
        }}
      />
      <Text size="xs" c="dimmed">
        Studio saves the key in an owner-only, unencrypted file in this
        checkout. It takes priority over {a.variable}
        {a.slug === "jarvis"
          ? " and the local CLI login"
          : a.slug === "lambda"
            ? " and macOS Keychain"
            : ""}
        .
      </Text>
      {a.slug === "jarvis" && (!a.cli || a.guard === "unconfigured") && (
        <Alert color="orange" title="Jarvis setup required">
          {!a.cli && (
            <>
              Install the Jarvis CLI on the scorer with{" "}
              <code>uv tool install jarvislabs</code>.{" "}
            </>
          )}
          {a.guard === "unconfigured" && (
            <>
              Before renting, confirm one-hour AutoPause or configure an
              independent timeout guard for this account.
            </>
          )}
        </Alert>
      )}
      {removing ? (
        <>
          <Text size="sm">
            Remove the saved {a.provider} key from this checkout? Environment
            and login settings will stay in place.
          </Text>
          <Group>
            <Button color="red" onClick={() => send("remove")}>
              Confirm removal
            </Button>
            <Button variant="default" onClick={() => setRemoving(false)}>
              Cancel
            </Button>
          </Group>
        </>
      ) : (
        <Group gap="xs">
          <Button
            disabled={!!busy || !typed}
            loading={busy === "save"}
            onClick={() => send("save")}
          >
            {a.saved ? "Replace key" : "Save key"}
          </Button>
          <Button
            variant="default"
            disabled={
              !!busy || typed || a.cli === false || (!a.source && !a.cli)
            }
            loading={busy === "check"}
            onClick={() => send("check")}
          >
            Check access
          </Button>
          {a.saved && (
            <Button
              variant="subtle"
              color="red"
              disabled={!!busy || typed}
              loading={busy === "remove"}
              onClick={() => setRemoving(true)}
            >
              Remove key
            </Button>
          )}
        </Group>
      )}
      {notice && (
        <Alert color={notice.error ? "red" : "blue"} role="status">
          {notice.message}
        </Alert>
      )}
    </Stack>
  );
}
