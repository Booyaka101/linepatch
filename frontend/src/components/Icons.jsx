import React from 'react';

function Icon({ size = 13, className, children }) {
  return (
    <svg className={className} width={size} height={size} viewBox="0 0 16 16" fill="none" aria-hidden="true">
      {children}
    </svg>
  );
}

export function BrandMark() {
  return (
    <Icon size={16} className="brand-mark">
      <rect x="0.75" y="0.75" width="14.5" height="14.5" rx="2" stroke="currentColor" strokeWidth="1.25" />
      <rect x="3" y="3" width="5.5" height="5.5" rx="0.75" fill="var(--accent)" />
      <line x1="10.25" y1="3.5" x2="13" y2="3.5" stroke="currentColor" strokeWidth="1.25" strokeLinecap="square" />
      <line x1="10.25" y1="6.5" x2="13" y2="6.5" stroke="currentColor" strokeWidth="1.25" strokeLinecap="square" />
      <line x1="3" y1="11.5" x2="13" y2="11.5" stroke="currentColor" strokeWidth="1.25" strokeLinecap="square" />
    </Icon>
  );
}

export function SunIcon() {
  return (
    <Icon size={15}>
      <circle cx="8" cy="8" r="3" stroke="currentColor" strokeWidth="1.5" />
      <path d="M8 1.75v1.5M8 12.75v1.5M1.75 8h1.5M12.75 8h1.5M3.6 3.6l1.05 1.05M11.35 11.35l1.05 1.05M12.4 3.6l-1.05 1.05M4.65 11.35L3.6 12.4" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
    </Icon>
  );
}

export function MoonIcon() {
  return (
    <Icon size={15}>
      <path d="M12.75 9.9A5.25 5.25 0 0 1 6.1 3.25a5.5 5.5 0 1 0 6.65 6.65z" stroke="currentColor" strokeWidth="1.5" strokeLinejoin="round" />
    </Icon>
  );
}

export function ChevronDownIcon({ className = 'select-chevron' }) {
  return (
    <Icon size={12} className={className}>
      <path d="M4.25 6.25L8 10l3.75-3.75" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
    </Icon>
  );
}

export function PlayIcon() {
  return (
    <Icon size={12}>
      <path d="M4.5 3.25L12.5 8l-8 4.75V3.25z" stroke="currentColor" strokeWidth="1.5" strokeLinejoin="round" />
    </Icon>
  );
}

export function PauseIcon() {
  return (
    <Icon size={12}>
      <path d="M5.5 3.25v9.5M10.5 3.25v9.5" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
    </Icon>
  );
}

export function FolderIcon() {
  return (
    <Icon>
      <path d="M2.25 4.25a1 1 0 0 1 1-1h3l1.5 1.75h5a1 1 0 0 1 1 1v5.75a1 1 0 0 1-1 1h-9.5a1 1 0 0 1-1-1V4.25z" stroke="currentColor" strokeWidth="1.5" strokeLinejoin="round" />
    </Icon>
  );
}

export function DownloadIcon() {
  return (
    <Icon>
      <path d="M8 2.5v7.5m0 0l-3-3m3 3l3-3M2.75 12.75h10.5" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
    </Icon>
  );
}

export function CloseIcon() {
  return (
    <Icon>
      <path d="M4 4l8 8M12 4l-8 8" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
    </Icon>
  );
}

export function SearchIcon() {
  return (
    <Icon>
      <circle cx="7" cy="7" r="4.25" stroke="currentColor" strokeWidth="1.5" />
      <path d="M10.25 10.25L13.5 13.5" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
    </Icon>
  );
}
