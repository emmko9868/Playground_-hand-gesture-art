import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Hand × Flower",
  description: "Control a blooming flower with your hand",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body className="w-full h-full overflow-hidden bg-black">{children}</body>
    </html>
  );
}
