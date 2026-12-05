import { clsx } from "clsx";
import { twMerge } from "tailwind-merge";

// Utilitas penggabung kelas Tailwind ala shadcn/ui
export function cn(...inputs) {
  return twMerge(clsx(inputs));
}
