import {
  HeadContent,
  Scripts,
  createRootRoute,
  Outlet,
} from "@tanstack/react-router";
import { MantineProvider, createTheme } from "@mantine/core";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { useState } from "react";
import "@mantine/core/styles.css";
import "@fontsource-variable/inter";
import "../style.css";
const theme = createTheme({
  fontFamily: "Inter Variable, sans-serif",
  defaultRadius: "md",
  primaryColor: "teal",
  primaryShade: 8,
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
    <html lang="en">
      <head>
        <meta charSet="utf-8" />
        <meta name="viewport" content="width=device-width, initial-scale=1" />
        <title>Parallax · Matches</title>
        <HeadContent />
      </head>
      <body>
        <MantineProvider theme={theme}>
          <QueryClientProvider client={client}>
            <Outlet />
          </QueryClientProvider>
        </MantineProvider>
        <Scripts />
      </body>
    </html>
  );
}
