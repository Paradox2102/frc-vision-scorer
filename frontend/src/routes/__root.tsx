import {
  HeadContent,
  Scripts,
  createRootRoute,
  Outlet,
} from "@tanstack/react-router";
import {
  ColorSchemeScript,
  MantineProvider,
  createTheme,
  localStorageColorSchemeManager,
} from "@mantine/core";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { useState } from "react";
import "@mantine/core/styles.css";
import "@fontsource-variable/inter";
import "../style.css";
import favicon from "../../../web/static/brand/favicon.svg?no-inline";
import ico from "../../../web/static/brand/favicon.ico?no-inline";
import touchIcon from "../../../web/static/brand/apple-touch-icon.png?no-inline";

const schemeKey = "parallax-studio-color-scheme";
const schemeManager = localStorageColorSchemeManager({ key: schemeKey });
const theme = createTheme({
  fontFamily: "Inter Variable, sans-serif",
  defaultRadius: "md",
  primaryColor: "blue",
  primaryShade: 6,
  colors: {
    // The original wordmark blue is shade 5. Shade 6 supports white labels.
    blue: [
      "#eff6ff",
      "#dbeafe",
      "#bfdbfe",
      "#93c5fd",
      "#60a5fa",
      "#3b82f6",
      "#2563eb",
      "#1d4ed8",
      "#1e40af",
      "#1e3a8a",
    ],
    dark: [
      "#e8eaf0",
      "#c7d0df",
      "#a0a8c0",
      "#7887a3",
      "#405072",
      "#2a3550",
      "#1a2035",
      "#131825",
      "#0f1422",
      "#0a0e1a",
    ],
  },
});
export const Route = createRootRoute({ component: Root });
function Root() {
  const [client] = useState(
    () =>
      new QueryClient({
        defaultOptions: { queries: { retry: 1, staleTime: 15000 } },
      }),
  );
  return (
    <html lang="en" suppressHydrationWarning>
      <head>
        <meta charSet="utf-8" />
        <meta name="viewport" content="width=device-width, initial-scale=1" />
        <ColorSchemeScript
          defaultColorScheme="auto"
          localStorageKey={schemeKey}
        />
        <link rel="icon" href={ico} sizes="32x32" />
        <link rel="icon" href={favicon} type="image/svg+xml" />
        <link rel="apple-touch-icon" href={touchIcon} />
        <title>Parallax · Matches</title>
        <HeadContent />
      </head>
      <body>
        <MantineProvider
          theme={theme}
          defaultColorScheme="auto"
          colorSchemeManager={schemeManager}
        >
          <QueryClientProvider client={client}>
            <Outlet />
          </QueryClientProvider>
        </MantineProvider>
        <Scripts />
      </body>
    </html>
  );
}
