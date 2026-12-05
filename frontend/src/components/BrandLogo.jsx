import React from "react";
import { BRAND_CONFIG } from "../config/brand";
import { cn } from "../lib/utils";

// Logo SVG minimalis: perpaduan bentuk geometris medis & garis detak/pulse
export function BrandLogo({ compact = false, size = "md", className }) {
  const iconSize = size === "sm" ? "h-7 w-7" : "h-9 w-9";
  return (
    <div className={cn("inline-flex items-center gap-2.5", className)}>
      <div
        className={cn(
          "flex shrink-0 items-center justify-center rounded-xl bg-teal-600 text-white shadow-sm dark:bg-teal-500 dark:text-slate-950",
          iconSize
        )}
      >
        <svg
          viewBox="0 0 28 28"
          fill="none"
          className="h-5 w-5"
          aria-hidden="true"
        >
          <circle
            cx="14"
            cy="14"
            r="10.5"
            stroke="currentColor"
            strokeOpacity="0.32"
            strokeWidth="1.6"
          />
          <path
            d="M5.5 14.5h3.8l2.1-5.2 3.3 10.2 2.4-5h5.4"
            stroke="currentColor"
            strokeWidth="2.1"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        </svg>
      </div>
      {!compact && (
        <div className="leading-none">
          <span className="text-base font-bold tracking-tight text-slate-900 dark:text-white">
            {BRAND_CONFIG.nameAccentPrefix}
            <span className="text-teal-600 dark:text-teal-400">
              {BRAND_CONFIG.nameAccentSuffix}
            </span>
          </span>
        </div>
      )}
    </div>
  );
}
