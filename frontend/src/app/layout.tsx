import type { Metadata } from "next";
import { Inter, JetBrains_Mono } from "next/font/google";
import "./globals.css";
import { Navbar } from "@/components/layout/Navbar";
import { Footer } from "@/components/layout/Footer";
import { ResearchDisclaimerBanner } from "@/components/layout/ResearchDisclaimerBanner";

const sans = Inter({ subsets: ["latin"], variable: "--font-sans" });
const mono = JetBrains_Mono({ subsets: ["latin"], variable: "--font-mono" });

export const metadata: Metadata = {
  title: "CardioLens AI — Explainable Cross-Cohort Heart Disease Research",
  description:
    "Research-backed, explainable tabular cardiovascular risk classification platform with multi-hospital validation, calibration diagnostics, and analytical SHAP attributions.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`${sans.variable} ${mono.variable}`}>
      <body className="min-h-screen flex flex-col bg-[#060d18] text-[#edf2f7]">
        <ResearchDisclaimerBanner />
        <Navbar />
        <main className="flex-1">{children}</main>
        <Footer />
      </body>
    </html>
  );
}
