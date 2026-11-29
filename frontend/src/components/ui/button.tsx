import * as React from "react";
import { cn } from "@/lib/utils";

export interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: "primary" | "secondary" | "outline" | "ghost";
  size?: "sm" | "md" | "lg";
}

export const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(
  ({ className, variant = "primary", size = "md", type = "button", ...props }, ref) => {
    const variants: Record<NonNullable<ButtonProps["variant"]>, string> = {
      primary:
        "bg-[#14b8a6] text-[#04101a] font-semibold hover:bg-[#2dd4bf] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#2dd4bf]",
      secondary:
        "bg-[#122035] text-[#edf2f7] border border-[#2d466b] hover:bg-[#192b46] hover:border-[#3c5c8c]",
      outline:
        "bg-transparent text-[#edf2f7] border border-[#2d466b] hover:border-[#14b8a6] hover:text-[#2dd4bf]",
      ghost: "bg-transparent text-[#9fb0c7] hover:text-[#edf2f7] hover:bg-[#122035]/60",
    };

    const sizes: Record<NonNullable<ButtonProps["size"]>, string> = {
      sm: "h-8 px-3 text-xs",
      md: "h-10 px-4 text-sm",
      lg: "h-12 px-6 text-sm tracking-wide",
    };

    return (
      <button
        ref={ref}
        type={type}
        className={cn(
          "inline-flex items-center justify-center gap-2 rounded-md transition-colors disabled:opacity-45 disabled:pointer-events-none cursor-pointer",
          variants[variant],
          sizes[size],
          className
        )}
        {...props}
      />
    );
  }
);
Button.displayName = "Button";
